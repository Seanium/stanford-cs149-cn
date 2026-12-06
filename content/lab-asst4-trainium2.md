本实验为 Stanford CS149（并行计算）第四次编程作业 **Assignment 4: Programming a Machine Learning Accelerator（AWS Trainium2 与 NKI 内核编程）** 的完整官方规范中文译本与初始源码清单。实验总分 **100 分**（另含最高 **6 分** Extra Credit），分为云端环境搭建、Trainium2/NeuronCore-v3 硬件架构导论、Part 1（向量加法与矩阵转置，30 分）以及 Part 2（融合 Conv2D + MaxPool 算子，70 分）。

---

## 作业概述（Overview）

在本次作业中，你将学习如何为 **[AWS Trainium2](https://aws.amazon.com/ai/machine-learning/trainium/)** 架构实现并优化计算内核（Kernel）。Trainium2 是一款专为机器学习设计的加速器，配备多个面向张量运算的专用加速引擎，以及由**软件显式管理（Software-Managed）**的片上高带宽存储（On-Chip SRAM），为各计算引擎提供极高带宽的数据供给。

本作业分为两个部分：
- **Part 1**：通过研究若干向量加法（Vector Addition）内核并亲自编写二维矩阵转置（Matrix Transpose）内核，熟悉 Trainium2 的硬件架构、片上存储布局与数据搬运模式。
- **Part 2**：在 Trainium2 上实现一个**融合卷积与最大池化层（Fused Convolution + MaxPool）**的高性能 NKI 内核。

总体而言，本次作业旨在：
1. 让你深入实践机器学习加速器底层张量计算与片上 SRAM 手动管理的工程细节；
2. 深刻体会**循环分块（Loop Blocking / Tiling）**与**算子融合（Loop Fusion）**等局部性优化手段在专用加速器上的决定性价值。

---

## 云端环境配置与容量块预订（Environment Setup）

本作业必须在配备 AWS Trainium2 加速器的云端虚拟机实例（`trn2.3xlarge`）上开发与实测。课程为每位学生提供可用于计费的 AWS 抵用券。

<div class="callout" markdown="1">
**计费与存储警示**：在结束当日实验后，请务必确认实例与容量块状态，避免无谓消耗配额；使用容量块期间请随时通过 Git 或 AWS EFS 备份代码，以免容量块到期回收实例后丢失工作成果。
</div>

### 1. 启用亚太（墨尔本）区域（`ap-southeast-4`）

本实验所用的 Trainium2 实例部署在 **Asia Pacific (Melbourne) / `ap-southeast-4`** 区域，该区域在 AWS 账户中**默认未启用**，启动实例前须先开启：
1. 点击 AWS 控制台右上角的区域下拉菜单；
2. 选择菜单底部的 **“Manage Regions”**；
3. 勾选 **“Asia Pacific (Melbourne)”**，点击右侧 **“Enable”** 完成启用。

### 2. 预订与续期容量块（Capacity Blocks for ML）

启动 `trn2.3xlarge` 实例前，必须先购买 **Capacity Blocks for ML**（强烈建议提前预订，即买即用既无保障也可能更贵）：

**购买步骤（`capacity-block.md`）：**
1. 登录 EC2 控制台（确认右上角区域已切换至 `ap-southeast-4 (Melbourne)`），在左侧 **Instances** 下拉菜单中点击 **“Capacity Reservations”**；
2. 选择 **“Capacity Blocks for ML”**（若此前已有预订记录，点击右上角 **“Create Capacity Reservations”**）；
3. 实例类型选择 **`trn2.3xlarge`**，其余配置保持默认，选定所需时长与开始日期，点击 **“Find Capacity Block”**；
4. 确认起止时间与预付总价，点击 **Next**；
5. 标签（Tags）页无需填写；
6. 再次核对全部设置并点击 **Create**。

**容量块计费与使用规则（`cloud_readme.md`）：**
- 截至 2025 年 10 月 31 日，预付费用约为 **\$2.25 / 小时**（7 天容量块约 **\$300**）；课程已为账户追加 **\$400** AWS 抵用额度（若额度耗尽且用途合理，课程组可覆盖额外费用）。
- 目前不支持按小于 1 天的粒度购买，可选时长为 **1 天至 14 天（按天递增）**。AWS 实际分配的最短容量块约 6 小时，且所有容量块均于 **11:30 am (UTC-07:00)** 结束，预付费用按实际时长线性计算。
- 容量块采用**预付费制**，一旦购买，空闲时间不会产生额外费用，因此容量块有效期内无需在空闲时关停实例。
- 若分多个时段开发（如 11 月 1–3 日与 11 月 10–13 日），需分别购买容量块并重新启动新实例。请使用私有 `Git` 仓库或 **AWS EFS（网络文件系统）** 持续保存代码。
- **续期（Extend Capacity Blocks）**：为避免到期后重建实例，可在容量块**尚未过期**时进入 **Capacity Reservations** 页面，选中处于 **active** 状态的容量块，依次点击右上角 **Actions → Extend Capacity Block**，选择延长时间并点击 **Find Capacity Block Extension → Extend**。

### 3. 启动虚拟机实例、SSH 端口转发与安装依赖

1. 在 `ap-southeast-4 (Melbourne)` 区域的 EC2 控制台左侧选择 **Images → AMIs**，将筛选条件切换为 **Private images**；
2. 选中课程共享的 **Ubuntu** 私有镜像（课程评测环境与该镜像一致），点击 **“Launch Instance from AMI”**；
3. 实例类型选择 **`trn2.3xlarge`**，关联已购买的 Capacity Block；
4. 在 **Key pair (login)** 中创建新密钥对并下载 `<key_name>.pem`，确认配置并启动实例；
5. 在本地修改密钥权限：`chmod 400 path/to/key_name.pem`；
6. 由于本作业需使用 `neuron-profile`（依赖本地 HTTP 服务端口 **3001** 与 InfluxDB 端口 **8086**），SSH 登录时必须通过 `-L` 参数转发这两个端口（**务必以 `ubuntu` 用户而非 `root` 登录**）：

```bash
ssh -i path/to/key_name.pem ubuntu@<public_dns_name> -L 3001:localhost:3001 -L 8086:localhost:8086
```

7. 登录实例后，克隆官方初始代码仓库并运行安装脚本：

```bash
git clone https://github.com/stanford-cs149/asst4-trainium2
cd asst4-trainium2
source install.sh
```

`install.sh` 会自动激活预装全部依赖的 Python 虚拟环境（`/opt/aws_neuronx_venv_pytorch_2_8/bin/activate`），将其写入 `~/.bashrc` 以便后续登录自动激活，并安装配置 InfluxDB 2 凭据（Org: `Stanford`，Bucket: `Asst4`）以支持 `neuron-profile`。

如需从远程实例拉取文件，可使用 `scp`：
```bash
scp -i <path-to-your-pem-file> ubuntu@<instance-IP-addr>:/path/to/file /path/to/local_file
```
如需关闭虚拟机，可在控制台停止或在终端执行 `sudo shutdown -h now`。

---

## Part 0：熟悉 Trainium2 与 NeuronCore 硬件架构

### Trainium2 架构概览

本实验使用的 `trn2.3xlarge` 实例配备单颗 **AWS Trainium2** 加速器芯片，芯片内部包含 **8 个 NeuronCore**。如下图所示，每个 NeuronCore 均配备独立的专用 HBM（高带宽显存），可视为一个完整的独立处理单元：内部集成专用片上存储，以及一组异构专用计算引擎——包括执行 $128 \times 128$ 矩阵运算的 **Tensor Engine**、执行 128 通道向量运算的 **Vector Engine**、**Scalar Engine** 与 **GpSimd Engine**。虽然单颗 Trainium2 芯片有 8 个 NeuronCore，但**本作业的所有内核均面向单个 NeuronCore 编写与执行**。

![Trainium2 芯片架构图：单颗芯片集成 8 个独立 NeuronCore 与 HBM 存储通道](/assets/images/asst4/trainium_chip.png)

![NeuronCore-v3 内部微架构：包含 Tensor Engine、Vector Engine、Scalar Engine、GpSimd Engine 以及片上 SBUF 与 PSUM](/assets/images/asst4/neuroncore_v3.png)

### Trainium2 存储层次结构

在 Assignment 3（CUDA）中，GPU 的存储层次包括主机内存、设备全局显存（Global Memory）、线程块共享内存（Shared Memory）及线程私有寄存器。Trainium2 同样采用四级存储层次：**主机内存（Host DRAM）**、**设备高带宽显存（HBM）**，以及两类高速片上存储——**SBUF（State Buffer，状态缓冲区）**与 **PSUM（Partial Sum Buffer，部分和缓冲区）**。由于本作业的内核仅操作设备端与片上存储，可忽略外部 Host DRAM，重点关注 **HBM、SBUF 与 PSUM**：

![Trainium2 存储层次结构：展示 Host DRAM、Device HBM 与片上 SBUF/PSUM 的容量与带宽关系](/assets/images/asst4/memory_hierarchy.png)

- **HBM（High-Bandwidth Memory）**：位于 Trainium2 设备上的主存，容量大（**96 GiB**）。在内核外部创建的数组（如 NumPy 数组）默认分配在 HBM 中。
- **SBUF（State Buffer）**：位于 NeuronCore 内部的片上 SRAM，容量远小于 HBM（**28 MiB**），但带宽高达 HBM 的 **约 20 倍**。程序员必须显式地将数据在 HBM 与 SBUF 之间搬运，才能供 NeuronCore 计算引擎使用。
- **PSUM（Partial Sum Buffer）**：一块小容量专用片上存储（**2 MiB**），专门用于存放并累加由 Tensor Engine 产生的矩阵乘法结果。

![NeuronCore 片上存储与计算引擎数据路径示意图](/assets/images/asst4/neuron_core.png)

在配备传统硬件缓存（Data Cache）的处理器上，片外内存中的哪些数据被复制到片上、何时驱逐，完全由硬件缓存组织结构与替换策略决定；从软件正确性角度看，缓存是透明的硬件实现细节。

与之截然不同，**NeuronCore 的片上存储完全由软件管理（Software-Managed）**。软件必须通过显式的数据搬运指令将数据在 HBM、SBUF 与 PSUM 之间来回搬移（由程序员在 NKI 中直接编排，或由 NKI 编译器分析生成）。因此，高效利用 NeuronCore 架构的最大挑战之一，正是**精准编排数据在多级存储与多计算引擎之间的流动**。

---

## Part 1：通过向量加法与矩阵转置掌握 NKI 编程模型（30 分）

本部分代码位于 `part1/` 目录：`kernels.py` 包含所有内核代码，`run_benchmark.py` 提供命令行接口，支持按不同向量/矩阵尺寸运行评测并可选导出剖析轨迹文件（`.neff` 与 `.ntff`）：

```text
usage: run_benchmark.py [-h] --kernel {naive,tiled,stream,transpose} -n N [-m M] [--profile_name PROFILE_NAME]

options:
  -h, --help            show this help message and exit
  --kernel {naive,tiled,stream,transpose}
  -n N
  -m M
  --profile_name PROFILE_NAME
                        Name used to save .NEFF and .NTFF files
```

### NKI 编程模型基础

**Neuron Kernel Interface（NKI）** 是面向 Trainium 设备的 Python 内核编程语言与编译器。所有 NKI 内核均由三类基本操作构成：
1. **数据加载（Load）**：将数据从 HBM 搬运至片上 SBUF；
2. **片上计算（Compute）**：在 NeuronCore 的各类计算引擎上执行张量运算；
3. **结果回写（Store）**：将输出从 SBUF 搬回 HBM。

Python 装饰器 `@nki.jit` 指示函数需编译并在 NeuronDevice 上运行（类比 CUDA C++ 中的 `__global__`），其输入参数默认是位于 HBM 中的张量。装饰器 `@nki.compiler.skip_middle_end_transformations` 用于关闭部分可能以非预期方式重排代码的编译器中端优化，使性能分析与调试结果更透明、可复现。

以 `vector_add_naive` 为例（仅适用于长度 $\le 128$ 的向量）：
- `a_vec` 与 `b_vec` 是在内核外部创建的 HBM 张量；
- `a_sbuf` 与 `b_sbuf` 是在 SBUF 中显式分配的 `(N, 1)` 缓冲区；
- `nisa.dma_copy` 在 HBM 与 SBUF 之间异步搬运数据（概念上类比 CUDA 的 `cudaMemcpyAsync`）；
- `nisa.tensor_scalar(..., nl.add, ...)` 调用 Vector Engine 执行向量加法（第二个操作数为形如 `(N, 1)` 的列向量或常量标量时，比通用 `tensor_tensor` 略快）。

![SBUF 二维存储布局示意图：第 0 维为分区维度 Partition Dimension (P ≤ 128)，第 1 维为自由维度 Free Dimension (F)](/assets/images/asst4/sbuf_layout.png)

**核心硬件规则：NKI 操作直接面向张量而非标量。** 片上存储 SBUF 与 PSUM 在物理上按二维数组组织：
- **第 0 维称为分区维度（Partition Dimension, $P$）**：NeuronCore 可沿分区维度并行加载和计算，但硬件强制限制 **$P \le 128$**。
- **第 1 维称为自由维度（Free Dimension, $F$）**：同一分区内连续排列的元素维度。

因此，在 `vector_add_naive` 中，由于一维向量 `a_vec` 唯一的维度被映射到分区维度，当向量长度超过 128 时便会触发硬件限制报错。

### Step 1：对向量分块以在 128 条计算通道上并行执行（6 分）

为支持长度超过 128 的向量，`vector_add_tiled` 使用标准 Python 切片语法 `Tensor[start:end]` 按 `ROW_CHUNK` 大小逐块处理，并采用 `nl.affine_range` 声明循环迭代之间不存在循环携带依赖（若存在循环携带依赖，则应使用 `nl.sequential_range`）。通常 `affine_range` 允许编译器更激进地跨引擎流水化；在禁用中端优化时，二者行为等价。

**实验任务：**
1. 保持初始值 `ROW_CHUNK = 1`，在向量长度 $N = 25600$ 下运行基准测试（可能耗时数分钟）：
   ```bash
   python run_benchmark.py --kernel tiled -n 25600
   ```
   记录执行时间（单位：$\mu\text{s}$）。
2. 在 `part1/kernels.py` 中将 `vector_add_tiled` 的 `ROW_CHUNK` 修改为 **`128`**（NeuronDevice 单次可并行加载的最大分区数），重新在 $N = 25600$ 下测量执行时间（$\mu\text{s}$）。计算相比 `ROW_CHUNK = 1` 的加速比，并解释性能大幅提升的原因（提示：思考每次从 HBM 并行加载 `ROW_CHUNK` 个元素并在 SBUF 上执行 `ROW_CHUNK` 宽向量加法的过程）。
3. 尝试将 `ROW_CHUNK` 设为 **`256`** 并运行 $N = 25600$。你会看到报错，请用一句话解释为何 `ROW_CHUNK = 256` 会失败。

### Step 2a：优化数据流式搬运（Improved Data Streaming，4 分）

虽然 `ROW_CHUNK = 128` 已跑满 Vector Engine 的 128 条并行通道，但每次仅搬运和计算 128 个元素（每条通道仅 1 个元素）。

每个 NeuronCore 配备 **16 个 DMA 引擎** 可并行执行数据传输，但每次发起 DMA 传输均存在固定的**建立与调度开销（Setup / Teardown Overhead）**。尽管 SBUF 的分区维度受限于 $P \le 128$，但单条向量指令的自由维度（Free Dimension）最高可达 **64K 元素**——即单条指令最多可在 HBM 与 SBUF 间搬运、并在 Vector Engine 上计算 $128 \times 64\text{K} = 8192\text{K}$ 个元素！

因此，`vector_add_stream` 通过 `reshape((128, M // 128))` 将一维向量重构为稠密二维矩阵（与 CUDA 中把二维网格展平为一维索引的过程恰好相反），从而在每次 DMA 传输中批量搬运多个 128 行块，显著摊销 DMA 启动开销。注意由于操作数变为二维张量 `(PARTITION_DIM, FREE_DIM)`，加法指令必须从 `nisa.tensor_scalar` 切换为 `nisa.tensor_tensor(a_tile, b_tile, op=nl.add)`。

![未 Reshape 的 1D DMA 传输模式：每次仅搬运 128×1 列块，DMA 启动次数多](/assets/images/asst4/non_reshaped_DMA.png)

![Reshape 后的 2D 流式 DMA 传输模式：沿 Free Dimension 批量加载 128×F 二维块，大幅摊销 DMA 开销](/assets/images/asst4/reshaped_DMA.png)

**实验任务：**
1. 以默认 `FREE_DIM = 2` 运行 `vector_add_stream`（$N = 25600$），记录执行时间（$\mu\text{s}$）及相对 Step 1（`ROW_CHUNK = 128`）的加速比。
2. 在 `part1/kernels.py` 中修改 `vector_add_stream` 的 `FREE_DIM`，使 $N = 25600$ 时的 DMA 传输次数降至最低。记录你选择的 `FREE_DIM`、执行时间（$\mu\text{s}$），以及分别相比 `FREE_DIM = 2` 与 Step 1（`ROW_CHUNK = 128`）的加速比。

### Step 2b：学习使用 `neuron-profile` 剖析流水线权衡（5 分）

选择自由维度 `FREE_DIM` 时存在根本性权衡：
1. **Tile 过小**：暴露显著的指令发射与 DMA 启动/收尾开销，引擎执行低效；
2. **Tile 过大**：削弱不同引擎间的**流水线重叠（Pipelining）**，且在存在数据复用时会显著增加 SBUF 内存压力（甚至溢出）。

本步骤使用 Neuron 官方性能剖析器 `neuron-profile` 观察“Free Dimension 并非越大越好”的现象。请确保已完成 `install.sh` 且 SSH 正确转发了 3001 与 8086 端口。

**实验任务：**
1. 将向量规模扩大 10 倍至 $N = 256000$：
   - 先设置 `FREE_DIM = 2000`，采集 `.neff`（编译后可执行文件）与 `.ntff`（硬件执行轨迹文件）：
     ```bash
     python run_benchmark.py --kernel stream -n 256000 --profile_name stream_256k_fd2k
     ```
     （若标准输出出现 `"hw profiler overview not found"`，可安全忽略。）
   - 再设置 `FREE_DIM = 1000`，以相同流程运行并保存为 `stream_256k_fd1k`。
2. 使用命令行摘要模式查看两组实验的执行指标：
   ```bash
   neuron-profile view --output-format summary-text -n stream_256k_fd2k.neff -s stream_256k_fd2k.ntff
   ```
   分别记录 `FREE_DIM = 2000` 与 `FREE_DIM = 1000` 下的 **`dma_transfer_count`**（DMA 传输次数）与 **`total_time`**（内核总执行时间，单位：秒）。
3. 尽管 `FREE_DIM = 1000` 发起了更多次 DMA 传输，其运行速度却更快！启动 `neuron-profile` 图形界面深入分析：
   ```bash
   neuron-profile view -n stream_256k_fd2k.neff -s stream_256k_fd2k.ntff
   ```
   在本地浏览器中打开终端输出的 `http://localhost:3001/profile/...` 链接，点击底部 `View Settings` 进行如下视图配置：
   - 将 `Instructions color group` 改为 `Instruction Type`；
   - 关闭 `Timeline display options` 下的 `Show individual NeuronCore layout`；
   - 关闭 `DMA display options` 下的 `Show expanded DMA`；
   - 点击底部 `Save`。

   ![neuron-profile 图形界面示例：按时间轴展示 DMA-E79、VectorE、Pending DMA Count 与 DMA Throughput 轨道](/assets/images/asst4/profiler_gui.png)

   重点悬停观察以下 4 条轨道：
   - **DMA-E79**：展示 DMA 引擎搬运输入输出数据的事件（核对指令数是否与 `nisa.dma_copy` 调用次数一致）；
   - **VectorE**：展示 Vector Engine 执行 `nisa.tensor_tensor` 加法的绿色条带；
   - **Pending DMA Count**：展示任意时刻挂起中的 DMA 传输数量；
   - **DMA Throughput**：展示设备带宽随时间的利用率曲线。

   在终端按 `Ctrl-C` 退出后，用同样方式打开 `stream_256k_fd1k` 的可视化分析（此前数据已暂存在 InfluxDB 中，可在浏览器中对比查看）。
4. 结合 `FREE_DIM = 2000` 与 `FREE_DIM = 1000` 的时间轴对比，简要解释为何 `FREE_DIM = 1000` 虽然 DMA 次数更多但总耗时更短（提示：引擎间流水线重叠 Pipelining）。

### Step 3：基于 Tensor Engine 的二维矩阵转置（15 分 = 10 编程 + 5 报告，另加 1 分 EC）

#### NeuronCore 上的矩阵运算与 Tensor Engine

Trainium2 的 **Tensor Engine** 围绕一个 **$128 \times 128$ 脉动阵列（Systolic Processing Array）** 构建，专门加速矩阵乘法与矩阵转置等核心矩阵算子。它从 SBUF 流式读入矩阵块，并将计算结果写入专用片上存储 **PSUM（2 MiB）**。Tensor Engine 支持对 PSUM 中任意地址执行原子的**读-加-写（Read-Add-Write）**操作，因此非常适合大规模分块矩阵乘法中的部分和原地累加。

![Tensor Engine 微架构：128×128 脉动阵列从 SBUF 读入操作数并输出累加结果至 PSUM](/assets/images/asst4/tensor_engine.png)

#### 编写 `matrix_transpose` 内核

在 `part1/kernels.py` 中补全 `matrix_transpose(a_tensor)`：输入形状为 `(M, N)`，输出形状为 `(N, M)`，保证 $M$ 和 $N$ 均为 128 的整数倍。
- **强制约束**：唯一允许使用的计算指令是 **`nisa.nc_transpose`**（调用 Tensor Engine 对尺寸 $\le 128 \times 128$ 的子块执行转置，结果写入 PSUM）。基础题中**禁止**使用 `nisa.dma_transpose` 或 `nl.transpose` 等其他计算指令；允许使用 `nisa.dma_copy`、`nl.ndarray`、`nisa.tensor_copy` 等内存指令。
- **关键提示**：`nisa.dma_copy` 只能在 SBUF 与 HBM 之间搬运数据，无法直接访问 PSUM。由于 `nisa.nc_transpose` 的输出位于 PSUM，必须先使用 **`nisa.tensor_copy`** 将其从 PSUM 拷贝至 SBUF，再由 `nisa.dma_copy` 写回 HBM。

**实验任务：**
1. 完成 `matrix_transpose` 实现，并在 $1024 \times 1024$ 矩阵上运行评测，记录执行时间（$\mu\text{s}$）：
   ```bash
   python run_benchmark.py --kernel transpose -n 1024
   ```
2. 在不使用剖析器的情况下，先从理论判断该内核是 **Memory-Bound（访存受限）** 还是 **Compute-Bound（计算受限）** 并给出解释；随后使用 `neuron-profile` 采集剖析数据验证你的判断，并用文字说明剖析图如何佐证结论（可附截图）。
3. **Extra Credit（1 分）**：优化转置内核以最小化延迟，要求在 $4096 \times 4096$ 矩阵上**不带 `--profile_name`** 测得的延迟 **$< 700\,\mu\text{s}$**。在 EC 部分可自由尝试 `nisa.nc_transpose` 以外的其他 NKI API，并在报告中简述定位性能瓶颈与优化的过程。

---

## Part 2：实现融合卷积与最大池化算子（70 分）

在 Part 2 中，你将在 `part2/conv2d.py` 内实现一个高性能 NKI 内核 `fused_conv2d_maxpool`，将卷积层（Conv2D）与最大池化层（MaxPool2D）**融合（Fused）**在片上完成，彻底消除将卷积中间结果写回 HBM 再重新读入的额外访存开销。

### NKI 分块矩阵乘法范例

与支持 $(128, 64\text{K})$ 自由维度的 Vector Engine 不同，Tensor Engine 执行单次矩阵乘法 $C = A \times B$（$A, B \in \text{SBUF}$，$C \in \text{PSUM}$）时存在严格的硬件 Tile 尺寸约束：
- **左操作数（Stationary Tile）**：在传入 `nisa.nc_matmul` 时必须为**转置形式** `lhsT` $= A^T$，形状上限为 **$(128, 128)$**（即 $K \le 128, M \le 128$）；
- **右操作数（Moving Tile）**：`rhs` $= B$，形状上限为 **$(128, 512)$**（即 $K \le 128, N \le 512$）；
- **输出累加块（PSUM Tile）**：$C$ 位于 PSUM，形状上限为 **$(128, 512)$**（即 $M \le 128, N \le 512$）。

官方给出的标准 NKI 分块矩阵乘法示例（已将高级 `nl.matmul` / `nl.load` / `nl.store` 降级为确定性更强的 `nisa.nc_matmul` 与 `nisa.dma_copy`）如下：

```python
@nki.compiler.skip_middle_end_transformations
@nki.jit
def nki_matmul_tiled_(lhsT, rhs, result):
  """NKI kernel to compute a matrix multiplication operation in a tiled manner"""

  K, M = lhsT.shape
  K_, N = rhs.shape
  assert K == K_, "lhsT and rhs must have the same contraction dimension"

  # Maximum free dimension of the stationary operand of general matrix multiplication on tensor engine
  TILE_M = nl.tile_size.gemm_stationary_fmax  # 128

  # Maximum partition dimension of a tile
  TILE_K = nl.tile_size.pmax  # 128

  # Maximum free dimension of the moving operand of general matrix multiplication on tensor engine
  TILE_N = nl.tile_size.gemm_moving_fmax  # 512

  # Use affine_range to loop over tiles
  for m in nl.affine_range(M // TILE_M):
    for n in nl.affine_range(N // TILE_N):
      # Allocate a tensor in PSUM
      res_psum = nl.zeros((TILE_M, TILE_N), nl.float32, buffer=nl.psum)

      for k in nl.affine_range(K // TILE_K):
        # Declare the tiles on SBUF
        lhsT_tile = nl.ndarray((TILE_K, TILE_M), dtype=lhsT.dtype, buffer=nl.sbuf)
        rhs_tile = nl.ndarray((TILE_K, TILE_N), dtype=rhs.dtype, buffer=nl.sbuf)

        # Load tiles from lhsT and rhs
        nisa.dma_copy(dst=lhsT_tile, src=lhsT[k * TILE_K:(k + 1) * TILE_K, m * TILE_M:(m + 1) * TILE_M])
        nisa.dma_copy(dst=rhs_tile, src=rhs[k * TILE_K:(k + 1) * TILE_K, n * TILE_N:(n + 1) * TILE_N])

        # Accumulate partial-sums into PSUM
        res_psum += nisa.nc_matmul(lhsT_tile[...], rhs_tile[...])

      # Copy the result from PSUM back to SBUF, and cast to expected output data-type
      res_sb = nl.copy(res_psum, dtype=result.dtype)
      nisa.dma_copy(dst=result[m * TILE_M:(m + 1) * TILE_M, n * TILE_N:(n + 1) * TILE_N], src=res_sb)
```

要点说明：
- **收缩维度（Contraction Dimension）**：即矩阵乘法中被乘加消去的公共维度 $K$。在 `nisa.nc_matmul(lhsT_tile, rhs_tile)` 中，`lhsT` 形状为 `[K, M]`、`rhs` 形状为 `[K, N]`，二者的第 0 维（Partition Dimension）均为收缩维 $K$，返回值为 $A \times B$（形状 `[M, N]`）。
- 内层沿 $K$ 维度遍历时，部分和持续累加在 `res_psum`（PSUM）中；仅当整块 `[TILE_M, TILE_N]` 累加完毕后，才拷贝回 SBUF 并转换数据类型写回 HBM。
- 强烈建议使用 `nki.isa` 底层接口（如 `nisa.nc_matmul`、`nisa.dma_copy`）替代 `nki.language` 高层接口，其降级行为更具确定性，可显著减少莫名编译错误。

### 二维卷积层概览（Convolution Layer）

卷积层将滤波器在输入特征图上滑动，在每个重叠区域内对空间二维窗口与全部输入通道执行逐元素乘加，并加上该滤波器的标量偏置（Bias），生成输出特征图的一个空间像素点。每个滤波器对应生成输出特征图的一个通道；应用 $C_{\text{out}}$ 个滤波器即可得到 $C_{\text{out}}$ 个输出通道。

![二维单通道卷积滑动窗口示意图](/assets/images/asst4/convolution.png)

![多通道 3D 卷积示例：5×5×3 滤波器作用于 32×32×3 RGB 输入图像生成 28×28×1 输出特征图（来源：Stanford CS231n）](/assets/images/asst4/cs231n_convolution.png)

![Conv2D 输入特征图、滤波器权重与输出特征图张量维度汇总](/assets/images/asst4/conv2d_summary.png)

为简化实现，本作业对卷积超参数做了明确约束：**仅需支持步长 `stride = 1`，且无需处理 `padding`**（输入特征图在传入内核前已完成必要的填充）。

### 将卷积映射为一系列独立矩阵乘法

比较 Conv2D 与矩阵乘法的数学表达式：

![二维卷积数学公式](/assets/images/asst4/conv2d_formula.png)

![矩阵乘法数学公式](/assets/images/asst4/matmul_formula.png)

与课堂中介绍的“为每个空间 Patch 展开成一行构造单个超大矩阵（`im2col`）”不同，本作业采用一种更契合 Trainium2 片上存储结构的归约方式——将卷积表达为 **$R \times S$ 次独立矩阵乘法的累加**：

![基于空间移位的卷积到矩阵乘法映射图：对每个滤波器位置 (i, j) 对齐移位后的输入并沿输入通道维度做矩阵乘加](/assets/images/asst4/conv2d_matmul_diagram.png)

具体地，将输入特征图的空间高宽展平为 `(Height × Width)`，对每个滤波器空间位置 $(i, j)$（$0 \le i < \text{Filter\_Height}$，$0 \le j < \text{Filter\_Width}$），取该位置的滤波器权重切片（形状 `Input_Channels × Output_Channels`），将输入特征图按偏移 $(i, j)$ 空间对齐后沿 `Input_Channels` 维执行矩阵乘法，并将所有 $(i, j)$ 的结果累加：

```python
# 算法级伪代码（未考虑硬件 Tile 尺寸限制）
# input 形状: (Input_Channels, Image_Height * Image_Width)
# weight 形状: (Filter_Height, Filter_Width, Input_Channels, Output_Channels)
# output 形状: (Output_Channels, Output_Height * Output_Width)

for i in range(Filter_Height):
    for j in range(Filter_Width):
        # 将输入张量按滤波器当前位置 (i, j) 做空间偏移对齐
        input_shifted = shift(input, (i, j))

        # 沿 Input_Channels 维做矩阵乘法并累加至 output
        output += matmul(transpose(weight[i, j, :, :]), input_shifted)
```

> 注意：上述代码仅为算法级描述；本作业的核心任务是将该算法高效映射到 Trainium2 的 SBUF/PSUM 存储层次与 Tensor/Vector 计算引擎之上。

### 最大池化层与算子融合规范（Fused Conv2D + MaxPool）

最大池化层（Max Pooling）在每个通道内部独立滑动窗口，取局部区域的最大值以压缩空间分辨率、减少计算量与过拟合风险。本作业简化超参数为单一参数 `pool_size`（同时代表窗口大小与步长），且仅取值 `1` 或 `2`：
- 当 `pool_size == 2` 时，执行标准 $2 \times 2$、步长 2 的最大池化；
- 当 `pool_size == 1` 时，最大池化退化为无操作（No-op），使同一套融合内核可灵活退化为纯卷积层。

![2×2 最大池化层（步长为 2）空间降采样示意图](/assets/images/asst4/maxpool.png)

![融合 Conv2D + MaxPool 内核计算示意图：6×6 输入经 3×3 卷积与 2×2 最大池化直接产出最终结果，无需将中间卷积输出写回 HBM](/assets/images/asst4/fused_kernel.png)

**函数接口与严格假设（`part2/conv2d.py`）：**
- `X`：输入批次图像，形状 `(batch_size, in_channels, input_height, input_width)`，保证 `in_channels % 128 == 0`；
- `W`：卷积核权重，形状 `(out_channels, in_channels, filter_height, filter_width)`，保证 `filter_height == filter_width`、`out_channels % 128 == 0`，且**权重总大小始终能完整放入 SBUF**；
- `bias`：偏置向量，形状 `(out_channels,)`；
- `pool_size`：池化尺寸与步长，取 `1` 或 `2`，保证 `out_height = input_height - filter_height + 1`、`out_width = input_width - filter_width + 1` 均能被 `pool_size` 整除，且单个 PSUM Bank 至少能容纳一行输出像素（`nl.tile_size.gemm_moving_fmax >= out_width`）；
- 返回值 `X_out`：形状 `(batch_size, out_channels, out_height // pool_size, out_width // pool_size)`，分配在 HBM。

提示：可使用 `nisa.tensor_reduce(nl.max, ...)` 辅助实现 MaxPool，使用 `nisa.tensor_tensor` / `nisa.tensor_scalar` 辅助实现 Bias 加法；`part2/conv2d_numpy.py` 提供了参考 NumPy 实现可供对照融合逻辑。

### 实现建议、测试方法与 NKI 编程要点

#### 推荐实现与调优路线
1. **正确性优先**：从最简情形入手（小图、无 Bias、无 MaxPool）→ 扩展至无法整张放入 SBUF 的大图（$224 \times 224$）→ 加入 Bias 加法 → 融合 MaxPool → 最后全力调优性能与冲击 EC。
2. **明确张量预处理与分块尺寸**：由于 `nisa.nc_matmul` 要求左操作数为转置态且第 0 维 $P \le 128$，需提前规划权重或输入的 Reshape 与转置，明确计算单个输出 Tile 所需的 `X` 与 `W` 子集。
3. **以局部性为导向编排循环顺序**：合理嵌套 Batch、滤波器 $(r, s)$ 与分块矩阵乘法循环，推荐使每个输出 Tile 的中间累加结果始终驻留在 **PSUM** 中，直至累加完全结束再一次性写回 SBUF（Output-Stationary）；在此基础上进一步优化外层循环顺序以最大化输入数据复用。
4. **用 `neuron-profile` 驱动性能调优**：定位时间轴中 Tensor Engine 闲置或利用率低下的空窗期，重构访存与流水结构以消除停顿。

#### 运行测试与采集 MFU

在 `part2/` 目录下运行测试脚本：
```bash
# 仅测试不带 MaxPool 的卷积正确性与性能
python3 test_harness.py

# 完整测试含 MaxPool 的融合算子
python3 test_harness.py --test_maxpool

# 使用 CPU 仿真器调试（配合 nl.device_print）
python3 test_harness.py --simulate

# 采集剖析轨迹以查看 MFU（注意：性能评分测试必须在无 --profile 下运行）
python3 test_harness.py --test_maxpool --profile my_conv
neuron-profile view -n my_conv_float16.neff -s my_conv_float16.ntff
```

在提交报告中，需简要阐述内核设计与优化历程，并汇报在 **`float16`** 与 **`float32`** 两种精度下通过 `neuron-profile` 测得的 **MFU（Model FLOPs Utilization）**——在 GUI 的 `Estimated MFU` 区域将鼠标悬停于 `Cumulative Utilization` 曲线末端即可读取最终 MFU 数值（顶部的缺失基准参数警告可忽略）：

![neuron-profile GUI 中读取 Estimated MFU（Cumulative Utilization 末端值）示意图](/assets/images/asst4/mfu.png)

#### NKI 开发高频注意事项
- **优先使用 `nki.isa` 底层 API**：计算操作使用 `nisa.nc_matmul`（替代 `nl.matmul`）、`nisa.tensor_scalar` / `nisa.tensor_tensor`（替代 `nl.add`）；数据搬运使用 `nisa.dma_copy()`（替代 `nl.load()` / `nl.store()`）；运算符参数必须传入 `op=nl.*`（切勿传 `math.sin` 等 Python 标准库函数）。
- **禁止使用嵌套函数**：所有辅助函数必须定义在模块顶层（Module Level）。
- **谨慎使用 CPU 仿真**：`--simulate` 会调用 `nki.simulate_kernel()` 并允许使用 `nl.device_print(str, tensor)` 打印中间张量，但仿真器与真机行为可能存在细微差异；若结果存疑，建议直接返回中间张量在真机排查。
- **区分原地修改与新建引用**：如 `nisa.dma_copy(src=..., dst=...)` 会就地写入 `dst`，而部分返回新张量的 API 若用 `x = ...` 会创建新数组而非修改原数组，原地修改应写作 `x[...] = ...`。
- **避免使用 Block Dimension**：该特性仅为纯软件抽象，不影响硬件执行，应展开为 Free Dimension 或使用张量列表。
- **张量索引规范**：优先使用整数切片（Integer Slicing）；需要高阶索引时使用 `nl.mgrid`；**禁止嵌套切片或嵌套 `mgrid`**（例如 `t[0:128, 128:256][0:64, 0:64]`），**禁止使用 `nl.arange()`**。

### Extra Credit：小图性能深度优化（+5 分）

使用 `neuron-profile` 对比大图（$224 \times 224$）与小图（$32 \times 16$）的 MFU，分析二者差异的根源，并针对小图重构融合卷积内核以达到更严格的性能阈值。
- **关键提示**：只要满足 PSUM 的硬件容量与维度约束，**`nisa.nc_matmul` 允许接受 $>2\text{D}$ 张量作为 `moving` 操作数**！报告中必须清晰阐述你的小图优化方案与实现步骤。

---

## 评分标准与提交流程（Grading & Hand-in）

正确性测试涵盖两类图像：**小图（$32 \times 16$）**与**大图（$224 \times 224$，无法整张装入 SBUF）**。必须通过全部正确性测试后，才会执行性能评分测试。性能评分设两档阈值：**宽松阈值（Relaxed，对应未充分优化参考内核的 120%，得 95% 性能分）**与**优化阈值（Optimized，对应优化参考内核的 120%，得 100% 满分）**；EC 测试仅设单一阈值（参考延迟的 120%）。

### 性能延迟硬性门槛（提取自 `part2/test_harness.py`）

| 精度 (`dtype`) | 图像尺寸 ($H \times W$) | 通道配置 ($C_{\text{in}}, C_{\text{out}}, K$) | 宽松阈值（95% 性能分） | 优化阈值（100% 满分 / EC 门槛） |
| :--- | :--- | :--- | ---: | ---: |
| `float32` | $224 \times 224$ | $256 \to 256, 3 \times 3$ | $\le 4964\,\mu\text{s}$ | $\le 4596\,\mu\text{s}$ |
| `float16` | $224 \times 224$ | $256 \to 256, 3 \times 3$ | $\le 1365\,\mu\text{s}$ | $\le 1002\,\mu\text{s}$ |
| `float32` | $32 \times 16$ (EC) | $256 \to 256, 3 \times 3$ | $\le 110\,\mu\text{s}$ | $\le 110\,\mu\text{s}$ |
| `float16` | $32 \times 16$ (EC) | $256 \to 256, 3 \times 3$ | $\le 84\,\mu\text{s}$ | $\le 84\,\mu\text{s}$ |

### 分值明细（满分 100 分 + 6 分 EC）

| 评分项 | 细项 | 分值 |
| :--- | :--- | ---: |
| **实验报告（Writeup）** | Part 1 问答与剖析（20 分）+ Part 2 实现说明与 MFU 分析（10 分） | **30 分** |
| **Part 1 矩阵转置** | `matrix_transpose` 正确性（10 分）+ $4096 \times 4096 < 700\,\mu\text{s}$（+1 分 EC） | **10 分 (+1 EC)** |
| **Part 2 正确性** | 小图（2.5）+ 大图（2.5）+ Bias（2.5）+ MaxPool（2.5） | **10 分** |
| **Part 2 性能（常规）** | 无 MaxPool FP16（17.5）+ 无 MaxPool FP32（17.5）+ 含 MaxPool FP16（7.5）+ 含 MaxPool FP32（7.5） | **50 分** |
| **Part 2 性能（EC）** | 小图四组配置（无/含 MaxPool × FP16/FP32，每项 1.25 分） | **+5 分 EC** |

### 打包与提交

在 Gradescope 提交两项文件（若组队请关联队友）：
1. 实验报告 `writeup.pdf`；
2. 运行 `sh create_submission.sh` 生成代码压缩包 `asst4.tar.gz`（包含 `part1/kernels.py` 与 `part2/conv2d.py`）：
   ```bash
   tar -czvf asst4.tar.gz part1/kernels.py part2/conv2d.py
   ```

---

## 官方完整初始代码清单（Official Starter Code）

以下完整保留官方仓库中全部 5 个核心 Python 源码文件（逐字一致，供对照与离线研读）。

### 1. `part1/kernels.py`

```python
"""
CS 149: Parallel Computing, Assigment 4 Part 1

This file contains the kernel implementations for the vector addition benchmark.

For Step 1 & 2, you should look at these kernels:
    - vector_add_naive
    - vector_add_tiled
    - vector_add_stream
For Step 3, you should look at this kernel:
    - matrix_transpose

It's highly recommended to carefully read the code of each kernel and understand how
they work. For NKI functions, you can refer to the NKI documentation at:
https://awsdocs-neuron-staging.readthedocs-hosted.com/en/nki_docs_2.21_beta_class/
"""

import numpy as np
import math

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa


"""
This is the naive implementation of a vector add kernel. 
Due to the 128 partition size limit, this kernel only works for vector sizes <=128.
"""
@nki.compiler.skip_middle_end_transformations
@nki.jit
def vector_add_naive(a_vec, b_vec):
    
    # Allocate space for the output vector in HBM
    out = nl.ndarray(shape=a_vec.shape, dtype=a_vec.dtype, buffer=nl.hbm)

    # Allocate space for the input vectors in SBUF and copy them from HBM
    a_sbuf = nl.ndarray(shape=(a_vec.shape[0], 1), dtype=a_vec.dtype, buffer=nl.sbuf)
    b_sbuf = nl.ndarray(shape=(b_vec.shape[0], 1), dtype=b_vec.dtype, buffer=nl.sbuf)
    
    nisa.dma_copy(src=a_vec, dst=a_sbuf)
    nisa.dma_copy(src=b_vec, dst=b_sbuf)

    # Add the input vectors
    res = nisa.tensor_scalar(a_sbuf, nl.add, b_sbuf)

    # Store the result into HBM
    nisa.dma_copy(src=res, dst=out)

    return out

"""
This is the tiled implementation of a vector add kernel.
We load the input vectors in chunks, add them, and then store the result
chunk into HBM. Therefore, this kernel works for any vector that is a
multiple of 128.
"""
@nki.compiler.skip_middle_end_transformations
@nki.jit
def vector_add_tiled(a_vec, b_vec):
    
    # Allocate space for the output vector in HBM
    out = nl.ndarray(shape=a_vec.shape, dtype=a_vec.dtype, buffer=nl.hbm)

    # Get the total number of vector rows
    M = a_vec.shape[0]
    
    # TODO: You should modify this variable for Step 1
    ROW_CHUNK = 1

    # Loop over the total number of chunks, we can use affine_range
    # because there are no loop-carried dependencies
    for m in nl.affine_range(M // ROW_CHUNK):

        # Allocate row-chunk sized tiles for the input vectors
        a_tile = nl.ndarray((ROW_CHUNK, 1), dtype=a_vec.dtype, buffer=nl.sbuf)
        b_tile = nl.ndarray((ROW_CHUNK, 1), dtype=b_vec.dtype, buffer=nl.sbuf)
        
        # Load a chunk of rows
        nisa.dma_copy(src=a_vec[m * ROW_CHUNK : (m + 1) * ROW_CHUNK], dst=a_tile)
        nisa.dma_copy(src=b_vec[m * ROW_CHUNK : (m + 1) * ROW_CHUNK], dst=b_tile)

        # Add the row chunks together
        res = nisa.tensor_scalar(a_tile, nl.add, b_tile)

        # Store the result chunk into HBM
        nisa.dma_copy(src=res, dst=out[m * ROW_CHUNK : (m + 1) * ROW_CHUNK])
    
    return out

"""
This is an extension of the vector_add_tiled kernel. Instead of loading tiles
of size (ROW_CHUNK, 1), we reshape the vectors into (PARTITION_DIM, FREE_DIM)
tiles. This allows us to amortize DMA transfer overhead and load many more
elements per DMA transfer.
"""
@nki.compiler.skip_middle_end_transformations
@nki.jit
def vector_add_stream(a_vec, b_vec):

    # Get the total number of vector rows
    M = a_vec.shape[0]

    # TODO: You should modify this variable for Step 2a
    FREE_DIM = 2

    # The maximum size of our Partition Dimension
    PARTITION_DIM = 128

    a_vec_re = a_vec.reshape((PARTITION_DIM, M // PARTITION_DIM))
    b_vec_re = b_vec.reshape((PARTITION_DIM, M // PARTITION_DIM))
    out = nl.ndarray(shape=a_vec_re.shape, dtype=a_vec_re.dtype, buffer=nl.hbm)

    # Loop over the total number of tiles
    for m in nl.affine_range(M // (PARTITION_DIM * FREE_DIM)):

        # Allocate space for a reshaped tile
        a_tile = nl.ndarray((PARTITION_DIM, FREE_DIM), dtype=a_vec.dtype, buffer=nl.sbuf)
        b_tile = nl.ndarray((PARTITION_DIM, FREE_DIM), dtype=b_vec.dtype, buffer=nl.sbuf)

        # Load the input tiles
        nisa.dma_copy(src=a_vec_re[:, m * FREE_DIM : (m + 1) * FREE_DIM], dst=a_tile)
        nisa.dma_copy(src=b_vec_re[:, m * FREE_DIM : (m + 1) * FREE_DIM], dst=b_tile)

        # Add the tiles together. Note that we must switch to tensor_tensor instead of tensor_scalar
        res = nisa.tensor_tensor(a_tile, b_tile, op=nl.add)

        # Store the result tile into HBM
        nisa.dma_copy(src=res, dst=out[:, m * FREE_DIM : (m + 1) * FREE_DIM])

    # Reshape the output vector into its original shape
    out = out.reshape(a_vec.shape)

    return out

"""
This kernel implements a simple 2D matrix transpose.
It uses a tile-based approach along with NKI's built-in transpose kernel,
which only works on tiles of size <= 128x128.
"""
@nki.compiler.skip_middle_end_transformations
@nki.jit
def matrix_transpose(a_tensor):
    M, N = a_tensor.shape
    out = nl.ndarray((N, M), dtype=a_tensor.dtype, buffer=nl.hbm)
    tile_dim = nl.tile_size.pmax  # this should be 128

    assert M % tile_dim == N % tile_dim == 0, "Matrix dimensions not divisible by tile dimension!"

    # TODO: Your implementation here. The only compute instruction you should use is `nisa.nc_transpose`.

    return out
```

### 2. `part1/run_benchmark.py`

```python
"""
CS 149: Parallel Computing, Assigment 4 Part 1

This script benchmarks various vector addition kernels using different optimization strategies.
It supports profiling and saving results in .neff and .ntff formats.

For Part 1, your task is to run this script, benchmarking the kernels, and reason about the results.
"""

import argparse
from argparse import RawTextHelpFormatter
import numpy as np
from kernels import (
    vector_add_naive,
    vector_add_tiled,
    vector_add_stream,
    matrix_transpose,
)
import subprocess
import neuronxcc.nki as nki

def benchmark_kernel(kernel, *args, profile_name=None):
    """
    Benchmark a vector addition kernel function and verify its correctness.

    This function runs a specified vector addition kernel on input arrays `a` and `b`, 
    measures its performance, and optionally saves profiling data. It compares the 
    kernel's output with the expected result from a standard NumPy operation to ensure 
    correctness.

    Parameters:
    -----------
    kernel : function
        The kernel function that performs vector addition.
    *args : list
        The arguments to be passed to the kernel.
    profile_name : str
        Name used to save .NEFF and .NTFF files.

    Returns:
    --------
    None
        This function prints the benchmark results and correctness validation to stdout.

    Raises:
    -------
    AssertionError
        If the kernel output does not match the expected NumPy result.
    """
    # run without benchmarking to verify correctness
    out = nki.baremetal(kernel)(*args)
    # expected result by numpy
    if kernel == matrix_transpose:
        out_np = args[0].T
    else:
        out_np = args[0] + args[1]
    print(f"\nCorrectness passed? {np.allclose(out, out_np)}")
    assert np.allclose(out, out_np)

    print("\nBenchmarking performance.........")
    if profile_name:
        bench_func = nki.benchmark(kernel, warmup=1, iters=10,
                                   save_neff_name="file.neff",
                                   save_trace_name=profile_name + ".ntff",
                                   additional_compile_opt="--disable-dge")
        bench_func(*args)
        subprocess.run(["mv", "file.neff", profile_name + ".neff"], check=True)
    else:
        bench_func = nki.benchmark(kernel, warmup=1, iters=10)
        bench_func(*args)

    p99_us = bench_func.benchmark_result.nc_latency.get_latency_percentile(99)
    print(f"\nExecution Time: {p99_us} μs")

def main():
    name_to_kernel = {
        "naive": vector_add_naive,
        "tiled": vector_add_tiled,
        "stream": vector_add_stream,
        "transpose": matrix_transpose,
    }
    parser = argparse.ArgumentParser(formatter_class=RawTextHelpFormatter)
    parser.add_argument("--kernel", type=str, choices=name_to_kernel.keys(), required=True)
    parser.add_argument("-n", type=int, required=True, help="Width of vector/matrix.")
    parser.add_argument("-m", type=int, help="Height of matrix. If not specified, defaults to n.")
    parser.add_argument("--profile_name", type=str, help="Name used to save .NEFF and .NTFF files for profiling.")
    args = parser.parse_args()

    # Generate random input arrays
    kernel = name_to_kernel[args.kernel]
    if kernel == matrix_transpose:
        mat = np.random.rand(args.m or args.n, args.n).astype(np.float32)
        kernel_args = [mat]
        print(f"\nRunning {kernel.__name__} with shape {mat.shape}")
    else:
        a = np.random.rand(args.n).astype(np.float32)
        b = np.random.rand(args.n).astype(np.float32)
        kernel_args = [a, b]
        print(f"\nRunning {kernel.__name__} with shape {a.shape}")
    
    # Run the specified kernel
    benchmark_kernel(kernel, *kernel_args, profile_name=args.profile_name)
    

if __name__ == "__main__":
    main()
```

### 3. `part2/conv2d.py`

```python
import numpy as np
import math

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa
from neuronxcc.nki import baremetal


"""
A fused convolution - maxpool kernel that you need to implement for Part 2.

Parameters:
    X: the input tensor
    W: the weights of the convolution filters.
    bias: the biases of the convolution filters.
    pool_size: the size of the pool filter and pool stride.

expect: X.shape == [batch_size, in_channels, input_height, input_width]
expect: W.shape == [out_channels, in_channels, filter_height, filter_width]
expect: bias.shape == [out_channels]
expect: filter_height == filter_width
expect: pool_size == 1 || pool_size == 2
expect: input_channels % 128 == 0
expect: output_channels % 128 == 0

out_height = input_height - filter_height + 1
out_width = input_width - filter_width + 1

out_pool_height = out_height // pool_size
out_pool_width = out_width // pool_size

The shape of the output should be [batch_size, out_channels, out_pool_height, out_pool_width]

"""
@nki.compiler.skip_middle_end_transformations
@nki.jit
def fused_conv2d_maxpool(X, W, bias, pool_size=1):

    batch_size, in_channels, input_height, input_width = X.shape
    out_channels, in_channels_, filter_height, filter_width = W.shape
    out_channels_ = bias.shape[0]

    assert (
        in_channels_ == in_channels and out_channels_ == out_channels
    ), f"Shape mismatch. {in_channels}, {in_channels_}, {out_channels}, {out_channels_}"

    out_height = input_height - filter_height + 1
    out_width = input_width - filter_width + 1

    out_pool_height = out_height // pool_size
    out_pool_width = out_width // pool_size
    
    # Can assume multiple of 128 to avoid using mask
    assert in_channels % 128 == out_channels % 128 == 0

    # Can assume one PSUM bank can at least fit one row of the pixels
    assert nl.tile_size.gemm_moving_fmax >= out_width

    # Initialize output array
    X_out = nl.ndarray(
        shape=(batch_size, out_channels, out_pool_height, out_pool_width),
        dtype=X.dtype,
        buffer=nl.hbm,
    )

    # Various tiling dimensions (You may want to define more of them)
    c_in_pmax = nl.tile_size.pmax
    n_tiles_c_in = in_channels // c_in_pmax

    # Process the images in batches
    for b in nl.affine_range(batch_size):
        raise RuntimeError("Please fill your implementation of computing convolution"
                           " of X[b] with the weights W and bias b, followed by a"
                           " maxpool and store the result in X_out[b]")

    return X_out
```

### 4. `part2/conv2d_numpy.py`

```python
import numpy as np
import torch


def conv2d_cpu_torch(X, W, bias, pad_size=0, pool_size=2):
    X = torch.tensor(X)
    W = torch.tensor(W)
    bias = torch.tensor(bias)

    conv_out = torch.nn.functional.conv2d(X, W, bias, stride=1, padding=pad_size)

    if pool_size > 1:
        return torch.nn.functional.max_pool2d(
            conv_out, kernel_size=pool_size, stride=pool_size
        )

    return conv_out

"""
A NumPy implementation of the forward pass for a convolutional layer.
"""
def conv_numpy(X, W, bias):
    out = None
    
    batch_size, in_channels, input_height, input_width = X.shape
    out_channels, _, filter_height, filter_width = W.shape

    H_out = 1 + (input_height - filter_height)
    W_out = 1 + (input_width - filter_width)

    out = np.zeros((batch_size, out_channels, H_out, W_out))
    for b in range(batch_size):
        for c in range(out_channels):
            for i in range(H_out):
                for j in range(W_out):
                    x_ij = X[b, :, i : i + filter_height, j : j + filter_width]
                    out[b, c, i, j] = np.sum(x_ij * W[c]) + bias[c]

    return out

"""
A NumPy implementation of the forward pass for a max-pooling layer.
"""
def maxpool_numpy(X, pool_size):
    out = None

    batch_size, in_channels, input_height, input_width = X.shape
    
    H_out = 1 + (input_height - pool_size) // pool_size
    W_out = 1 + (input_width - pool_size) // pool_size

    out = np.zeros((batch_size, in_channels, H_out, W_out))

    for b in range(batch_size):
        for i in range(H_out):
            for j in range(W_out):
                h_start = i * pool_size
                w_start = j * pool_size
                x_ij = X[b, :, h_start : h_start + pool_size, w_start : w_start + pool_size]
                out[b, :, i, j] = np.amax(x_ij, axis=(-1, -2))

    return out
```

### 5. `part2/test_harness.py`

```python
import numpy as np
import math

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa
from neuronxcc.nki import baremetal
from neuronxcc.nki import benchmark

from conv2d import fused_conv2d_maxpool as conv2d

from conv2d_numpy import conv2d_cpu_torch
import logging
import argparse

import subprocess

logging.disable(logging.OFF)


def save_trace(profile_name):
    """Run the profiler and save the NEFF and NTFF files with the specified name."""
    subprocess.run(
        [
            "neuron-profile",
            "capture",
            "-n",
            profile_name + ".neff",
            "-s",
            profile_name + ".ntff",
        ],
        check=True,
    )

    print(
        f"\nNEFF / NTFF files generated with names: {profile_name + '.neff'}, {profile_name + '.ntff'}"
    )


def test_correctness_conv2d_kernel(
    kernel,
    simulate=False,
    use_larger_images=False,
    use_bias=False,
    use_maxpool=False,
):
    if not simulate:
        kernel = baremetal(kernel)
    ref_impl = conv2d_cpu_torch

    input_channels_list = [128, 256]
    output_channels_list = [128, 256]
    kernel_size_list = [3]
    batch_size_list = [4]
    image_dims_list = [(32, 16)]
    pool_size = 2 if use_maxpool else 1

    if use_larger_images:
        input_channels_list = [256]
        output_channels_list = [256]
        image_dims_list = [(224, 224)]

    for input_channels in input_channels_list:
        for output_channels in output_channels_list:
            for kernel_size in kernel_size_list:
                for batch_size in batch_size_list:
                    for image_dims in image_dims_list:
                        X = np.random.rand(
                            batch_size, input_channels, image_dims[0], image_dims[1]
                        ).astype(np.float32)
                        W = np.random.rand(
                            output_channels, input_channels, kernel_size, kernel_size
                        ).astype(np.float32)
                        bias = (
                            np.zeros(output_channels).astype(np.float32)
                            if not use_bias
                            else np.random.rand(output_channels).astype(np.float32)
                        )

                        args = [X, W, bias]
                        kwargs = {"pool_size": pool_size}

                        out = kernel(*args, **kwargs)
                        out_ref = ref_impl(*args, **kwargs)

                        if not np.allclose(out, out_ref):
                            print(
                                f"Output mismatch for {input_channels=}, {output_channels=}, {kernel_size=}, "
                                f"{batch_size=}, {image_dims=}, {use_bias=}, {use_maxpool=}"
                            )
                            return False

    return True


def test_performance_conv2d_kernel(
    kernel,
    dtype=np.float32,
    batch_size=1,
    in_channels=256,
    out_channels=256,
    image_height=224,
    image_width=224,
    kernel_height=3,
    kernel_width=3,
    pool_size=1,
    profile=None
):
    # a performance requirement map (dtype, image_height) ->
    # [relaxed performance threshold, optimized performance threshold]
    performance_requirements_by_dtype_size = {
        (np.float32, 224): [4964, 4596],
        (np.float16, 224): [1365, 1002],
        (np.float32, 32): [110, 110],
        (np.float16, 32): [84, 84],
    }

    X = np.random.rand(batch_size, in_channels, image_height, image_width).astype(dtype)
    W = np.random.rand(out_channels, in_channels, kernel_height, kernel_width).astype(
        dtype
    )
    bias = np.random.rand(out_channels).astype(dtype)

    args = [X, W, bias]
    kwargs = {"pool_size": pool_size}

    bench_kwargs = {}
    if profile:
        bench_kwargs = {
            "save_neff_name": profile,
            "additional_compile_opt": "--disable-dge",
        }
    bench_func = nki.benchmark(warmup=5, iters=20, **bench_kwargs)(kernel)
    bench_func(*args, **kwargs)
    p99_us = bench_func.benchmark_result.nc_latency.get_latency_percentile(99)
    print(f"\n\nExecution Time for student implementation: {p99_us} μs")

    if p99_us > (thresh := performance_requirements_by_dtype_size[(dtype, image_height)][0]):
        print(f"Performance requirement not met: must be under {thresh} μs")
        return False, False
    elif p99_us > (thresh := performance_requirements_by_dtype_size[(dtype, image_height)][1]):
        print(f"Performance requirement partially met (90% credit): for full credit, must be under {thresh} μs")
        return True, False
    else:
        return True, True


def get_performance_score(test_result, total_score):
    relaxed_result, optimized_result = test_result
    if optimized_result:
        print("Performance test passed 😍")
        return total_score
    elif relaxed_result:
        print("Can you make it faster? 🧐")
        # students get most of the score with meeting the relaxed time constraint
        return total_score * 0.95
    else:
        print("Performance test failed 😢")
        return 0


# write a function g which when passed a function f, returns a new function that when called with some *args
# and **kwargs, calls nki.simulate_kernel(f, *args, **kwargs) and returns the result
def simulate_kernel_wrapper(kernel):
    def temp_func(*args, **kwargs):
        return nki.simulate_kernel(kernel, *args, **kwargs)

    return temp_func


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test_maxpool", action="store_true", help="Run the kernel with pool_size=2"
    )
    parser.add_argument(
        "--profile", type=str, default=None, help="File to save the .neff file"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Use nki.simulate_kernel to run student implementation on CPU",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for random number generation"
    )

    args = parser.parse_args()

    np.random.seed(args.seed)

    if args.simulate:
        conv2d = simulate_kernel_wrapper(conv2d)

    correctness_score = 0.0
    performance_score = 0.0
    ec = 0.0

    # --------- CORRECTNESS TESTS ---------
    correctness_tests = [
        {
            "use_larger_images": False,
            "use_bias": False,
            "use_maxpool": False,
        },
        {
            "use_larger_images": True,
            "use_bias": False,
            "use_maxpool": False,
        },
        {
            "use_larger_images": True,
            "use_bias": True,
            "use_maxpool": False,
        },
    ]
    if args.test_maxpool:
        correctness_tests.append({
            "use_larger_images": True,
            "use_bias": True,
            "use_maxpool": True,
        })
    
    for test_case in correctness_tests:
        print("\nRunning correctness test for conv2d kernel with "
              f"{'larger' if test_case['use_larger_images'] else 'smaller'} image"
              f"{' + bias' if test_case['use_bias'] else ''}"
              f"{' + maxpool' if test_case['use_maxpool'] else ''}"
              f"{' [simulated]' if args.simulate else ''}...", end=" ", flush=True)
            
        test_result = test_correctness_conv2d_kernel(conv2d, simulate=args.simulate, **test_case)
        if test_result:
            correctness_score += 2.5
            print("Passed 😎")
        else:
            print("Failed 😢")
    
    if correctness_score < 2.5 * len(correctness_tests):
        print("Correctness failed, skipping performance tests.")
        exit()
    
    # --------- PERFORMANCE TESTS ---------
    performance_tests = [
        {
            "pool_size": 1,
            "dtype": np.float32,
        },
        {
            "pool_size": 1,
            "dtype": np.float16,
        },
    ]
    if args.test_maxpool:
        performance_tests.extend([{
            "pool_size": 2,
            "dtype": np.float32,
        }, {
            "pool_size": 2,
            "dtype": np.float16,
        }])
    
    for test_case in performance_tests:
        pool_str = "with maxpool" if test_case['pool_size'] == 2 else "no maxpool"
        dtype_str = "float16" if test_case['dtype'] == np.float16 else "float32"
        print(f"\nComparing performance with reference kernel ({pool_str}, {dtype_str})...", end=" ", flush=True)

        profile = None
        if args.profile is not None:
            profile = f"{args.profile}{'_pool' if test_case['pool_size'] == 2 else ''}_{dtype_str}.neff"
        
        test_result = test_performance_conv2d_kernel(conv2d, profile=profile, **test_case)
        performance_score += get_performance_score(test_result, 17.5 if test_case['pool_size'] == 1 else 7.5)

        if profile:
            save_trace(profile.replace(".neff", ""))

    # --------- EXTRA CREDIT TESTS ---------
    ec_tests = [test | {"image_height": 32, "image_width": 16} for test in performance_tests]
    for test_case in ec_tests:
        pool_str = "with maxpool" if test_case['pool_size'] == 2 else "no maxpool"
        dtype_str = "float16" if test_case['dtype'] == np.float16 else "float32"
        print(f"\nComparing performance with reference kernel ({pool_str},"
              f" {dtype_str}, smaller image)... [EC] ", end=" ", flush=True)

        profile = None
        if args.profile is not None:
            profile = f"{args.profile}{'_pool' if test_case['pool_size'] == 2 else ''}_{dtype_str}_smaller.neff"
        
        test_result = test_performance_conv2d_kernel(conv2d, profile=profile, **test_case)
        ec += get_performance_score(test_result, 1.25)

        if profile:
            save_trace(profile.replace(".neff", ""))
    
    print(
        f"Your final score is {'' if args.test_maxpool else '(without maxpool)'}: ",
        f"{correctness_score + performance_score + ec} / {60.0 if args.test_maxpool else 42.5}"
    )
    print(
        f"Correctness: {correctness_score}\tTotal obtainable: {10.0 if args.test_maxpool else 7.5}"
    )
    print(
        f"Performance: {performance_score}\tTotal obtainable: {50.0 if args.test_maxpool else 35}"
    )
    print(f"Extra Credit: {ec}\tTotal obtainable: {5.0 if args.test_maxpool else 2.5}")
```
