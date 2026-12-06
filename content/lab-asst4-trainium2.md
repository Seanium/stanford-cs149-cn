本页为 Stanford CS149（Parallel Computing，并行计算）第四次编程作业 **Assignment 4: Programming a Machine Learning Accelerator**（原版截止时间：11 月 13 日周四 23:59；满分 **100 分**，另含最高 **6 分**额外加分）的完整官方规范中文精译与初始代码（Starter Code）全量走读。全篇严格忠实于上游 `README.md`、`cloud_readme.md` 与 `capacity-block.md`，涵盖云端环境与容量块配置、**Part 0**（Trainium2 与 NeuronCore 架构导论）、**Part 1**（通过向量加法与矩阵转置掌握 NKI 编程模型，30 分 + 1 分 EC）以及 **Part 2**（实现融合卷积与最大池化算子，70 分 + 5 分 EC）。如需对照硬件数据流拆解、分块策略推演与交互式精学笔记，可随时切换至 **[交互精学版 →](../guide/lab-asst4-trainium2/)**，并配合前置课程 **[Lecture 09：DNN 推理](../lec09-dnninference/)**、**[Lecture 10：专用加速器架构](../lec10-accelerators/)** 与 **[Lecture 11：可编程硬件](../lec11-proghardware/)** 一同研读。

---

## 作业概述（Overview）

在本次作业中，你将学习如何为 [AWS Trainium2](https://aws.amazon.com/ai/machine-learning/trainium/) 架构实现并优化计算内核（Kernel）。Trainium2 配备多个面向张量运算的专用加速处理引擎，以及由**软件显式管理**（Software-Managed）的片上存储（On-Chip Storage），能够为这些计算引擎提供极高带宽的数据供给。

本作业分为两个部分：
- 在 **Part 1** 中，你将通过研究若干简单的向量加法（Vector Addition）内核，并亲自编写一个二维矩阵转置（Matrix Transpose）内核，熟悉 Trainium 硬件架构与数据搬运模式。
- 在 **Part 2** 中，你将在 Trainium2 上实现一个**融合卷积与最大池化层**（Fused Convolution + MaxPool Layer）。

总体而言，本次作业将帮助你：
1. 深入实践加速器底层张量处理以及片上静态随机存取存储器（On-Chip SRAM）手动管理的工程细节。
2. 深刻体会**循环分块**（Loop Blocking）与**循环融合**（Loop Fusion）等局部性保持优化（Locality-Preserving Optimizations）的核心价值。

---

## 环境配置（Environment Setup）

你将在配备 Trainium 加速器的 AWS 虚拟机实例上编写并测试代码。请严格按照下方收录的 `cloud_readme.md` 与 `capacity-block.md` 指南完成云端实验机的创建与配置。

成功登录 AWS 实例后，请使用如下命令从课程 GitHub 仓库下载本次作业的初始代码（Starter Code）：

```bash
git clone https://github.com/stanford-cs149/asst4-trainium2
```

下载 Assignment 4 代码仓库后，进入 `asst4-trainium2` 目录并**运行课程组提供的安装脚本**：

```bash
cd asst4-trainium2
source install.sh
```

该安装脚本会自动激活包含本次作业全部所需依赖的 Python [虚拟环境](https://builtin.com/data-science/python-virtual-environment)（`/opt/aws_neuronx_venv_pytorch_2_8/bin/activate`），同时修改你的 `~/.bashrc` 文件以便今后每次登录机器时自动激活该虚拟环境；最后，脚本还会安装并配置 InfluxDB 凭据（Org：`Stanford`，Bucket：`Asst4`），使你能够正常使用 `neuron-profile` 性能剖析工具。

### AWS 云端实例与容量块配置指南（`cloud_readme.md` 与 `capacity-block.md`）

你需要在 Amazon Web Services（AWS）虚拟机实例上运行本作业，课程组会发放可用于计费的学生 AWS 抵用券（Coupons）。

> **注意（NOTE）**：每天结束工作后，如使用按需实例请务必关机（SHUT DOWN）避免整夜消耗配额；而对于下方预付费的 Capacity Block（容量块），请务必在容量块到期前通过 Git 或 AWS EFS 及时保存代码。

#### 1. 启用亚太（墨尔本）区域（`ap-southeast-4`）

本作业使用的 Trainium2 实例位于亚太（墨尔本）区域（Asia Pacific (Melbourne)，`ap-southeast-4`），该区域在 AWS 账户中**默认未启用**，启动 Trainium2 实例前必须先开启：
1. **第一步**：点击 AWS 控制台右上角的区域下拉菜单。
2. **第二步**：选择下拉菜单底部的“**Manage Regions**”，进入区域管理页面。
3. **第三步**：勾选“**Asia Pacific (Melbourne)**”左侧的复选框，并点击右侧的“**Enable**”按钮完成启用。

#### 2. 预订与续期容量块（Capacity Blocks for ML）

启动 `trn2.3xlarge` 实例前，必须购买 **Capacity Blocks for ML**（强烈建议提前预订；临近使用时才购买既不保证有余量，价格也可能更高）。

**购买容量块步骤**（参考 [AWS 官方文档](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-purchase.html)）：
1. 登录 [AWS EC2 控制台](https://ap-southeast-4.console.aws.amazon.com/console/home?region=ap-southeast-4)（确保右上角区域为 `ap-southeast-4 (Melbourne)`），在左侧 **Instances** 下拉菜单中点击“**Capacity Reservations**”。
2. 在页面中选择“**Capacity Blocks for ML**”（如果此前已经创建过容量预订，请点击右上角的“**Create Capacity Reservations**”）。
3. 实例类型选择 **`trn2.3xlarge`**，其余选项保持默认并核对配置，选定所需时长与开始日期，然后点击“**Find Capacity Block**”。
4. 确认容量块的开始日期、结束日期与预付总价，点击 **Next**。
5. 标签（Tags）页无需填写。
6. 再次核对全部设置并点击 **Create**。

**容量块计费与使用说明**：
- 截至 2025 年 10 月 31 日，预付费用为 **\$2.25 / 小时**（7 天容量块约 **\$300**）。
- 目前不支持以小于 1 天的粒度购买，每位学生可按 **1 天至 14 天（以天递增）** 指定时长；AWS 实际分配的时间以最接近的可供时段为准（粗略估计最短容量块为 6 小时，且所有容量块均在 **11:30 am (UTC-07:00)** 结束），预付总价按实际时长线性计算。
- 若你计划分多个时段完成作业（例如 11 月 1–3 日与 11 月 10–13 日），需分别购买独立的容量块并在后续时段重新启动新实例。请务必使用 `Git` 保存代码（**容量块结束前切记推送保存！**），或使用 **AWS EFS（网络文件系统）** 自动持久化你的开发进度。
- 在现有容量块**尚未过期**之前，你可以按 [AWS 续期指南](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-extend.html) 对其续期，避免到期后重建实例：进入 **Capacity Reservations** 页面，选中处于 **active** 状态的容量块，点击右上角 **Actions → Extend Capacity Block**，选择延长时间并依次点击 **Find Capacity Block Extension → Extend**。
- 容量块采用预付费机制，一旦购买，使用时长不再额外计费，因此有效期内空闲时无需关闭实例。
- 课程组建议每次仅购买数天的容量块，若需要更多开发时间再续期或重新配置。
- 为抵消费用，课程已向学生账户追加 **\$400** AWS 抵用额度（若未收到或作业期间额度耗尽且用途合理，请联系课程组，课程组将覆盖合理范围内的额外支出）。

#### 3. 创建虚拟机、SSH 端口转发与代码同步

1. 在 `ap-southeast-4 (Melbourne)` 区域的 AWS 控制台左侧点击 **All services → EC2**，在左侧面板 **Images** 下选择 **AMIs**。
2. 在下拉筛选菜单中切换至 **Private images**。
3. 所有 CS149 学生均可访问共享的前两个私有镜像：选择 **Ubuntu** 版本（课程组将使用完全相同的镜像评测你的提交），点击“**Launch Instance from AMI**”。
4. 选择 **`trn2.3xlarge`** 实例类型，并关联已购买的 Capacity Block。
5. 在 `Key pair (login)` 区域点击 `Create a new key pair` 创建新密钥对，本地会下载 `<key_name>.pem` 私钥文件。核对全部信息后启动实例。
6. 在实例详情页点击 `Connect` → `SSH` 标签获取公网 IPv4 DNS 名称，先在本地修改私钥权限：`chmod 400 path/to/key_name.pem`。
7. 由于本作业需使用 `neuron-profile`（依赖 InfluxDB 存储剖析数据），登录时必须将本地端口 **3001**（`neuron-profile` 默认 HTTP 服务端口）与 **8086**（InfluxDB 默认端口）转发至远端，**且务必以 `ubuntu` 用户而非 `root` 用户登录**：

```bash
ssh -i path/to/key_name.pem ubuntu@<public_dns_name> -L 3001:localhost:3001 -L 8086:localhost:8086
```

> **警告（WARNING）**：如果在创建实例后、配置期间需要暂时离开，请务必妥善管理实例状态，避免白白消耗课程配额或产生计划外费用。

**代码同步与关机**：强烈建议在私有 Git 仓库中进行开发以防代码丢失并便于回溯历史版本；也可在本地使用 `scp` 拉取远端文件：

```bash
scp -i <path-to-your-pem-file> ubuntu@<instance-IP-addr>:/path/to/file /path/to/local_file
```

结束使用虚拟机时，可在控制台点击停止，或在终端执行：

```bash
sudo shutdown -h now
```

---

## Part 0：熟悉 Trainium 与 NeuronCore 硬件架构

### Trainium 架构概览

首先，让我们来认识 Trainium 加速器。

本作业使用的 `Trn2.3xlarge` 实例配备单颗 Trainium 设备，芯片内部包含 **8 个 NeuronCore**。如下图所示，每个 NeuronCore 都拥有专属的高带宽显存（HBM，High-Bandwidth Memory）。每个 NeuronCore 可被视为一个独立完整的处理单元，既配备专属的片上存储，也集成了多种专用计算引擎——例如执行 $128 \times 128$ 矩阵运算的 **Tensor Engine**（张量引擎）、执行 128 通道宽度向量运算的 **Vector Engine**（向量引擎）等。虽然单颗 Trainium 设备拥有 8 个 NeuronCore，但在本作业中，我们编写的所有内核均运行在**单个 NeuronCore** 之上。

![Trainium2 芯片架构图：单颗芯片集成 8 个 NeuronCore 与对应的 HBM 存储通道](/assets/images/asst4/trainium_chip.png)

![NeuronCore-v3 微架构框图：展示内部四大专用计算引擎及片上 SBUF 与 PSUM 存储](/assets/images/asst4/neuroncore_v3.png)

关于单个 NeuronCore 内部四个独立计算引擎的更多架构细节，请参阅 [AWS NeuronCore-v3 官方文档](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v3.html)。

### Trainium 存储层次结构

在 [Assignment 3（CUDA 编程）](../lab-asst3/) 中，我们学习的核心概念之一是 CUDA 所抽象的 GPU 存储层次：主机主存（Host Memory）、GPU 设备全局显存（Global Memory）、每个线程块独占的共享内存（Shared Memory）以及每个 CUDA 线程私有的局部/寄存器存储。在 Trainium 上，存储层次同样由四个层级构成：**主机内存**（Host DRAM）、**设备显存**（HBM），以及两种高速片上存储——**SBUF**（State Buffer，状态缓冲区）与 **PSUM**（Partial Sum Buffer，部分和缓冲区）。由于本作业编写的内核仅面向设备端与片上存储，我们可以忽略位于 Trainium 设备外部的 Host DRAM，重点关注 **HBM、SBUF 与 PSUM**。

![Trainium2 存储层次结构：展示 Host DRAM、Device HBM 与片上 SBUF、PSUM 的层级、容量与带宽](/assets/images/asst4/memory_hierarchy.png)

- **HBM**：位于 Trainium 设备上的高带宽显存。HBM 是设备的主存，提供大容量存储空间（**96 GiB**）。绝大多数在内核外部创建的数据对象（例如 NumPy 数组）默认均分配在 HBM 中。
- **SBUF**：位于 NeuronCore 内部的片上存储（On-Chip Storage）。相比 HBM，SBUF 的容量小得多（**28 MiB**），但带宽却高出得多（约为 HBM 带宽的 **20 倍**）。程序员必须显式地将数据在 HBM 与 SBUF 之间来回搬运，才能使用 NeuronCore 的计算引擎进行运算。
- **PSUM**：一块小容量专用存储体（**2 MiB**），专门用于存放由 Tensor Engine 计算产生的矩阵乘法结果。

![NeuronCore 片上存储（SBUF、PSUM）与各计算引擎之间的数据通路示意图](/assets/images/asst4/neuron_core.png)

回想配备传统硬件数据缓存（Data Cache）的系统：将片外内存中的哪些数据复制到片上缓存、何时替换驱逐，全部由硬件缓存依据其组织结构与替换策略自动决策。软件只需按内存地址发起加载指令，硬件便负责将数据取回并在缓存中维护副本以加速后续访问。换言之，从软件正确性的角度看，缓存并不存在——它只是对软件透明的硬件实现细节。

与之形成鲜明对比的是，**NeuronCore 中的片上存储完全由软件管理（Software-Managed）**。这意味着软件必须通过显式的数据搬运指令，主动将数据移入和移出这些存储空间——要么由程序员在代码中显式描述每一次数据搬运，要么由 NKI 编译器分析程序并生成相应的数据搬运操作。高效发挥 NeuronCore 架构性能的最大挑战之一，正是在于精准地编排数据在整个硬件机器中的流动。

---

## Part 1：通过向量加法与矩阵转置学习 NKI（30 分）

在本部分中，我们将首先通过若干不同实现版本的向量加法应用，带你掌握 Trainium 编程模型的基础概念；随后，你将亲手编写一个用于转置二维矩阵的简单内核。

本部分对应的全部代码位于 `/part1` 目录中。具体而言，此处讨论的向量加法与转置内核均在 `kernels.py` 中实现。此外，我们还提供了一个测试脚本 `run_benchmark.py`，通过便捷的命令行接口支持以不同向量/矩阵尺寸运行这些内核，并提供可选参数用于采集性能剖析指标：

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

### NKI 编程模型

**Neuron Kernel Interface**（NKI，神经元内核接口）是用于为 Trainium 设备开发计算内核的编程语言与编译器。NKI 内核使用 Python 编写，围绕三类核心 NKI 操作展开：
1. **数据加载**（Loading Data）：将数据从 HBM 加载至片上 SBUF。
2. **片上计算**（Computation）：在 NeuronCore 的各类计算引擎上执行运算。
3. **结果写回**（Storing Outputs）：将输出结果从 SBUF 存回 HBM。

作为入门示例，下面这段代码展示了如何使用 NKI 实现向量加法。请注意，`@nki.jit` 是一个 Python 装饰器，用于标记该函数应当被编译并在 NeuronDevice 上执行——这非常类似于 CUDA C++ 中使用 `__global__` 修饰符将函数标记为在 GPU 设备端编译执行的内核函数。

与 CUDA 内核参数对应 GPU 设备全局显存中的数组相类似，被 `@nki.jit` 装饰的 Python 函数的输入参数也是驻留在 HBM 中、可供 NeuronCore 访问的张量。装饰器 `@nki.compiler.skip_middle_end_transformations` 用于关闭部分可能以非预期方式变换内核的编译器中端优化，从而让调试和性能分析过程更清晰可控。

在以下代码中，假设 `a_vec` 与 `b_vec` 是位于 HBM 中、长度为 128 的向量。（当向量长度超过 128 时，这段代码将无法正常工作，我们很快就会解释原因。）

```python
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
```

对上述代码逐项拆解如下：
- `a_vec` 与 `b_vec` 是在内核外部创建的 NumPy 数组，默认驻留在 HBM 中。
- `a_sbuf` 与 `b_sbuf` 是在 SBUF 中显式分配的数组，其元素数量与数据类型和 `a_vec`、`b_vec` 保持一致。
- `nisa.tensor_scalar(..., nl.add, ...)` 调用 Vector Engine 执行向量加法。函数名中的 `tensor_scalar` 表明第二个操作数预期为一个列向量（形状为 `(N, 1)`）或一个常量标量，这使得它比通用的 `tensor_tensor` 运算略快一些。
- `nisa.dma_copy` 负责在 HBM 与 SBUF 之间搬运相关数据（概念上类似于 NVIDIA GPU 上的 `cudaMemcpyAsync`）。

![SBUF 二维片上存储布局示意图：第 0 维为分区维度 Partition Dimension (P)，第 1 维为自由维度 Free Dimension (F)](/assets/images/asst4/sbuf_layout.png)

**阅读上述代码时，请务必注意：NKI 指令直接操作的是张量，而非单个标量。** 具体来说，片上存储器 SBUF 与 PSUM 均将数据组织为**二维存储数组**（2D Memory Arrays）：
- 二维数组的第 0 维称为**分区维度**（Partition Dimension，记作 `P`）。
- 第 1 维称为**自由维度**（Free Dimension，记作 `F`）。

NeuronCore 能够沿分区维度**并行地**加载并处理数据，但**硬件架构同时强制规定：分区维度的大小不得超过 128**。换句话说，当你把一个张量从 HBM 加载至 SBUF 时，该张量的分区维度最多只能为 128。（关于自由维度的硬件限制，我们将在稍后讨论。）

正因如此，在上面的 `vector_add_naive` 代码中，由于 `a_vec` 与 `b_vec` 是一维向量，它们唯一的维度就充当了分区维度，因而长度受限于 128 个元素——也就是说，这段代码只适用于长度不超过 128 的向量。

### Step 1：对向量分块以在 128 条计算通道上并行执行（6 分）

为了让代码能够处理长度大于 128 的向量，我们需要将向量切分为若干数据块（Chunk，即原始张量的子集）逐块加载处理：

```python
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
```

上述示例将向量的行切分为单元素块（每块仅含 1 个向量元素——没错，这非常低效，我们马上就会改进它）。代码通过标准 Python 切片语法 `Tensor[Index:Index:...]` 实现向量索引。有关 NKI 张量索引的更多细节，请参阅 [NKI Tensor Indexing 文档](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/programming_model.html#nki-tensor-indexing)。

代码中使用的 [affine_range](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/api/generated/nki.language.affine_range.html) 用于生成循环迭代序列，功能类似 Python 内置的 `range`，但它要求各次迭代之间**不存在循环携带依赖**（Loop-Carried Dependencies）。对于存在循环携带依赖的场景，NKI 另外提供了 [sequential_range](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/api/generated/nki.language.sequential_range.html)。

在正常情况下，`affine_range` 允许 NKI 编译器更激进地优化循环迭代，以提升跨计算引擎的流水线并行度。不过，由于本作业为了保证透明性与可复现性而关闭了编译器中端优化，这两种循环原语在此处的实际表现基本等价。

**你需要完成的任务**：
1. 保持初始设置 `ROW_CHUNK = 1`，在向量长度为 `25600` 的输入上运行上述 `vector_add_tiled` 实现（*该测试可能需要耗时数分钟*）。使用以下命令运行：

   ```bash
   python run_benchmark.py --kernel tiled -n 25600
   ```

   执行时间是多少微秒（$\mu\text{s}$）？

2. 请记住，NeuronDevice 单次可并行加载的最大分区大小（行数）为 `128`。在 `kernels.py` 中修改 `vector_add_tiled`，使其使用 `ROW_CHUNK = 128`。记录 `ROW_CHUNK = 128` 时在向量长度 `25600` 下的执行时间（单位：$\mu\text{s}$）。相比 `ROW_CHUNK = 1`，`ROW_CHUNK = 128` 在向量长度 `25600` 下快了多少倍？你认为它为何更快？（*提示*：请将执行过程理解为每次从 HBM 并行加载 `ROW_CHUNK` 个元素，随后在 SBUF 上执行一条宽度为 `ROW_CHUNK` 的向量加法指令。）

3. 尝试将 `ROW_CHUNK` 设为 `256`，并在向量长度 `25600` 上运行 `vector_add_tiled`。你将看到一条报错信息。请用一句话解释为什么设置 `ROW_CHUNK = 256` 会触发错误。

### Step 2a：改进数据流式传输（4 分）

到目前为止，我们已经利用了 Vector Engine 能够使用全部 128 条向量通道并行计算的特性——每条通道负责从单个 SBUF/PSUM 分区中流式读取/写回 1 个元素。

然而，通过沿**自由维度**（Free Dimension）流式传输更多元素，我们还能进一步大幅提升性能。为此，让我们深入理解直接内存访问（Direct Memory Access，DMA）传输。你可以将一次 DMA 传输（即一次 `nisa.dma_copy` 调用）视为一条独立的异步操作，负责将一整块数据从 HBM 搬运到 SBUF，或反向写回。

每个 NeuronCore 配备了 **16 个 DMA 引擎**，可以并行处理不同的数据传输任务。但需要注意，每次配置一次 DMA 传输并向 DMA 引擎派发任务都会带来固定的启动与调度开销（Setup Overhead）。为了降低这部分开销，高效的实现应当力求在**单次传输中搬运尽可能多的数据**，从而摊销（Amortize）DMA 传输的启动成本。

尽管 SBUF 张量的第一维（分区维度）最大不能超过 `128`，但单条 SBUF 向量指令的第二维（自由维度）上限高达 **64K 个元素**。这意味着仅用**单条指令**就可以从 HBM 向 SBUF 加载 $128 \times 64\text{K} = 8192\text{K}$ 个元素！不仅如此，我们还可以在单条 `nisa.tensor_tensor` 指令中完成两个包含 8192K 个元素的 SBUF 分块（Tile）的向量加法。因此，我们不应为向量的每一个 128 元素块单独发起一次 `nisa.dma_copy`，而应当在每次 DMA 传输请求中成批搬运多个 128 行的数据块。这种流式批处理方式能够显著摊销数据传输所需的启动时间。

为了降低 DMA 传输开销，我们需要将一维向量**重塑**（Reshape）为二维分块矩阵，而不是保持一维线性数组。回想在 Assignment 3 中，CUDA 线程块按二维网格覆盖整幅图像，为了将线程映射到像素，我们计算全局线性索引将二维网格展平为一维；而在 NeuronCore 上，重塑过程恰好是其逆运算——目标是将一维向量折叠为一个稠密的二维矩阵。NumPy 提供了内置的 [reshape 函数](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html)，可以将数组重塑为你所需要的任意形状。

![未 Reshape 的 1D DMA 传输示意图：每次仅沿分区维度搬运 128×1 列块，DMA 传输次数多](/assets/images/asst4/non_reshaped_DMA.png)

![Reshape 后的 2D 流式 DMA 传输示意图：将向量重塑为二维矩阵，沿自由维度批量搬运 128×F 数据块以摊销 DMA 启动开销](/assets/images/asst4/reshaped_DMA.png)

请仔细阅读 `vector_add_stream`，它在 `vector_add_tiled` 的基础上扩展，减少了 DMA 传输次数：

```python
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
```

**你需要完成的任务**：
1. 保持默认参数 `FREE_DIM = 2` 运行上述 `vector_add_stream` 实现。对于向量长度 `25600`，它耗时多少微秒（$\mu\text{s}$）？与 Step 1 中 `ROW_CHUNK = 128` 的 `vector_add_tiled` 相比快了多少倍？
2. 当前的 `vector_add_stream` 仅略微减少了 DMA 传输次数，其实还可以进一步压低。请在 `kernels.py` 中修改 `vector_add_stream` 的 `FREE_DIM` 值，使长度为 `25600` 的向量所需的 DMA 传输次数降至最低。

   你选择了哪个 `FREE_DIM` 值？在该 `FREE_DIM` 值下，向量长度 `25600` 的执行时间是多少微秒（$\mu\text{s}$）？

   采用你选择的 `FREE_DIM` 后，`vector_add_stream` 相比 `FREE_DIM = 2` 的版本快了多少倍？相比 Step 1 中 `ROW_CHUNK = 128` 的 `vector_add_tiled` 又快了多少倍？

### Step 2b：学习使用 `neuron-profile`（5 分）

在选择分块（Tile）的自由维度大小时，存在一项根本性的权衡（Trade-off）：
1. **Tile 尺寸过小**：会暴露出显著的指令发射与 DMA 配置开销，导致计算引擎执行效率低下。
2. **Tile 尺寸过大**：往往会削弱不同引擎之间的**流水线并行**（Pipelining），并且在需要数据复用的场景下造成极高的 SBUF 内存压力（所谓“内存压力”，是指 SBUF 容量可能被迅速占满甚至溢出）。

截至目前，我们探索了将 Tile 尺寸尽可能放大以摊销指令开销与 DMA 启动/收尾（Setup / Teardown）成本的好处。接下来，我们将探究为什么“把自由维度设得越大越好”并不总是最优解。

本步骤需要使用面向 NeuronDevice 的官方性能剖析工具：`neuron-profile`，它能提供应用在 NeuronCore 上执行的精细性能分析。为确保剖析器正常运行，请确认你已执行[环境配置](#环境配置environment-setup)中的安装脚本，并在 SSH 登录实例时正确转发了 `3001` 与 `8086` 端口。再次提醒，登录命令应为：

```bash
ssh -i path/to/key_name.pem ubuntu@<public_dns_name> -L 3001:localhost:3001 -L 8086:localhost:8086
```

（为何需要端口转发的详细说明见前文 AWS 配置指南。）

**你需要完成的任务**：
1. 这一次，我们将向量长度扩大 10 倍，从 `25600` 增加至 `256000` 个元素，以便清晰观察 Tile 过大所引发的性能权衡。

   首先，在 `vector_add_stream` 中设置 `FREE_DIM = 2000`。与前面步骤一样运行内核，但这次我们要将编译产物保存为 **`.neff`** 文件，并将硬件执行轨迹保存为 **`.ntff`** 轨迹文件。使用以下命令在 `256000` 长度向量上运行 `vector_add_stream`，并以 `stream_256k_fd2k` 为前缀保存文件：

   ```bash
   python run_benchmark.py --kernel stream -n 256000 --profile_name stream_256k_fd2k
   ```

   执行完毕后，目录下会生成两个文件：`stream_256k_fd2k.neff` 与 `stream_256k_fd2k.ntff`。（你可能会在标准输出中看到 `"hw profiler overview not found"` 的提示错误——可放心忽略，无需担心。）

   接下来，用完全相同的流程，在 `FREE_DIM = 1000`、向量长度 `256000` 下运行 `vector_add_stream`，并将编译后的内核和执行轨迹保存为前缀 `stream_256k_fd1k` 的文件。

2. 借助生成的剖析文件，我们可以通过 `neuron-profile` 工具收集内核执行指标——这些指标对后续分析与优化你的内核极具价值。运行以下命令，以文本摘要形式查看 `FREE_DIM = 2000` 时 `vector_add_stream` 的执行指标：

   ```bash
   neuron-profile view --output-format summary-text -n stream_256k_fd2k.neff -s stream_256k_fd2k.ntff
   ```

   你会看到按字母顺序排列的一系列执行指标摘要。重点关注以下两项指标：
   - **`dma_transfer_count`**：DMA 传输总次数
   - **`total_time`**：内核总执行时间（单位：秒）

   当 `FREE_DIM = 2000` 时，内核执行时间是多少秒？共发生了多少次 DMA 传输？

   用相同命令查看 `FREE_DIM = 1000` 的执行指标摘要：当 `FREE_DIM = 1000` 时，内核执行时间是多少秒？共发生了多少次 DMA 传输？

3. 尽管 `FREE_DIM = 1000` 的版本发起了**更多次** DMA 传输，它的执行速度却反而**更快**！让我们深入剖析背后的原因。

   我们可以利用 `neuron-profile` 的图形化界面（GUI）更深入地检视内核执行细节。运行以下命令启动 `FREE_DIM = 2000` 版本的图形化剖析视图：

   ```bash
   neuron-profile view -n stream_256k_fd2k.neff -s stream_256k_fd2k.ntff
   ```

   运行命令后，终端会输出类似下面的一行链接：

   ```text
   View profile at http://localhost:3001/profile/...
   ```

   将该 `http` 链接复制粘贴到你本地的任意浏览器中，即可查看深度的剖析可视化图表。（页面顶部可能弹出若干警告提示，直接忽略即可。）

   > **注意（NOTE）**：只有当你在 SSH 登录实例时正确转发了 `3001` 与 `8086` 端口，本地浏览器才能成功打开该页面。

   页面中会呈现一张由剖析器生成的时间轴视图，直观展示下发给不同硬件引擎的指令随时间的排布情况。

   为了更清晰地服务于本次分析，请点击页面底部的 `View Settings` 并完成以下设置：
   - 将 `Instructions color group` 修改为 `Instruction Type`；
   - 关闭 `Timeline display options` 下的 `Show individual NeuronCore layout`；
   - 关闭 `DMA display options` 下的 `Show expanded DMA`；
   - 点击最底部的 `Save`。

   完成上述配置后，剖析器时间轴视图应类似下图所示：

   ![neuron-profile 图形界面示例：展示 DMA-E79、VectorE、Pending DMA Count 与 DMA Throughput 轨道随时间的变化](/assets/images/asst4/profiler_gui.png)

   你还可以将鼠标悬停在图中的各个事件条上以查看详情。请重点悬停观察以下四个轨道类别：
   - **DMA-E79**：展示 DMA 引擎在相应缓冲区之间搬运输入输出数据的事件（不妨数一数指令条数——它是否与预期调用 `nisa.dma_copy` 的次数一致？）。
   - **VectorE**：展示 Vector Engine 通过 `nisa.tensor_tensor` 将两个输入向量相加的过程（在图中应以绿色高亮显示）。
   - **Pending DMA Count**：展示任意时刻处于挂起等待状态的 DMA 传输数量。
   - **DMA Throughput**：展示设备内存带宽利用率随时间的变化。

   随后，在终端中按 `Ctrl-C` 退出当前的 `neuron-profile view` 进程。请注意，由于 `FREE_DIM = 2000` 的剖析数据已暂存于 InfluxDB 数据库中，你仍可在浏览器标签页中继续查看它。按照同样的步骤，再启动 `FREE_DIM = 1000` 版本的 GUI 可视化分析。

4. 对比分析 `vector_add_stream` 在 `FREE_DIM = 2000` 与 `FREE_DIM = 1000` 两种配置下的 GUI 时间轴图表，简要解释为什么 `FREE_DIM = 1000` 尽管需要更多次 DMA 传输，其总执行时间却比 `FREE_DIM = 2000` 更短（*提示*：流水线重叠 Pipelining）。

   欢迎自由探索 `neuron-profile` GUI 中的其他功能。你也可以打开底部工具栏中的 `Summary` 标签页——其中展示了与第 2 题中 `neuron-profile view --output-format summary-text ...` 完全相同的摘要指标。如需了解更多用法，可查阅 [neuron-profile 用户指南](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/neuron-profile-user-guide.html) 以及 [NKI 性能优化指南](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/nki_perf_guide.html)。

### Step 3：矩阵转置（15 分 = 10 分编程 + 5 分报告，另加 1 分 EC）

#### NeuronCore 上的矩阵运算

在动手编码之前，我们先了解如何在 NeuronCore 上执行矩阵运算。如前所述，NeuronCore 内置了多种计算引擎，各自针对特定类型的算术操作进行了深度优化。其中，Trainium 上的 **Tensor Engine** 专门用于加速矩阵运算，例如矩阵乘法与矩阵转置。

![Tensor Engine 硬件架构示意图：128×128 脉动阵列从 SBUF 流式读入矩阵数据，并将累加结果写入 PSUM](/assets/images/asst4/tensor_engine.png)

上图展示了 Tensor Engine 的微架构。Tensor Engine 围绕一个 $128 \times 128$ 的[脉动处理阵列](https://gfxcourses.stanford.edu/cs149/fall25/lecture/proghardware/slide_10)（Systolic Processing Array）构建：它从片上存储 SBUF 中流式读入矩阵输入数据，并将计算结果写入同样位于片上的 PSUM 存储器。与 SBUF 类似，PSUM 也是高速片上存储，但其容量远小于 SBUF（2 MiB 对比 28 MiB），且专用于存放 Tensor Engine 计算出的矩阵乘法输出。尤为关键的是，Tensor Engine 能够对 PSUM 中的每一个地址执行原子的**读-加-写**（Read-Add-Write）操作。因此，在以分块方式执行大规模矩阵乘法时，PSUM 非常适合用于将各个分块乘法的中间结果不断原地累加到同一个输出块中。

#### 编写转置内核

在进入 Part 2 真正复杂的矩阵乘法卷积内核之前，你需要先尝试编写一个“热身”内核，利用 Tensor Engine 完成二维矩阵转置。请查看 `part1/kernels.py` 中的初始代码框架。你的内核需要接收一个形状为 `(M, N)` 的二维张量作为输入，并返回其转置后的二维张量，形状为 `(N, M)`。对 `M` 与 `N` 的唯一约束是：二者均为最大分区维度 `128` 的整数倍。

```python
@nki.compiler.skip_middle_end_transformations
@nki.jit
def matrix_transpose(a_tensor):
    M, N = a_tensor.shape
    out = nl.ndarray((N, M), dtype=a_tensor.dtype, buffer=nl.shared_hbm)
    tile_dim = 128

    assert M % tile_dim == N % tile_dim == 0, "Matrix dimensions not divisible by tile dimension!"

    # TODO: Your implementation here. The only compute instruction you should use is `nisa.nc_transpose`.

    return out
```

> **说明**：实际仓库 `part1/kernels.py` 中对应代码行使用 `buffer=nl.hbm` 与 `tile_dim = nl.tile_size.pmax`（值为 `128`），请直接以仓库中的初始文件为基础进行补全。

要执行实际的转置计算，你必须调用内置指令 [nisa.nc_transpose](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_transpose.html#nki.isa.nc_transpose)——该指令利用 Tensor Engine 对尺寸不超过 $128 \times 128$ 的分块执行转置，并将结果存入 PSUM。基础部分中**禁止**使用其他任何计算指令，包括 `nisa.dma_transpose` 或 `nl.transpose`。（当然，内存搬运与分配指令如 `nisa.dma_copy` 和 `nl.ndarray` 是允许的。）

由于待转置矩阵的尺寸远大于 $128 \times 128$，你的内核必须自行管理数据块在 HBM 与 SBUF 之间的搬运。不妨回顾前文的向量加法内核，参考它们是如何分配片上缓冲区并调度数据块移动的。

> **提示（TIP）**：`nisa.dma_copy` 仅支持操作位于 SBUF 或 HBM 中的张量。由于 `nisa.nc_transpose` 的输出结果位于 PSUM 中，你需要先将其拷贝到 SBUF，再写回 HBM。[nisa.tensor_copy](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_copy.html#nki.isa.tensor_copy) 指令在此处会非常有用。

**你需要完成的任务**：
1. 在 `kernels.py` 中补全 `matrix_transpose` 内核实现，然后使用以下命令在 $1024 \times 1024$ 矩阵上测试并记录执行时间（单位：$\mu\text{s}$）：

   ```bash
   python run_benchmark.py --kernel transpose -n 1024
   ```

2. 在不使用剖析器的情况下，请先从理论角度判断你的转置内核是**访存受限**（Memory-Bound）还是**计算受限**（Compute-Bound），并给出理由。随后，仿照之前剖析 `vector_add_stream` 的方法，使用 `neuron-profile` 对你的转置代码进行剖析并验证你的判断。（报告中可附剖析截图，但**必须**提供文字说明，阐述剖析数据如何佐证你的结论。）

3. **额外加分（Extra Credit，1 分）**：优化你的矩阵转置实现以尽可能降低延迟。要获得该加分，你的内核在 $4096 \times 4096$ 矩阵转置上的延迟必须达到 **$< 700\,\mu\text{s}$**。请务必**在不传入 `--profile_name` 的情况下**测量最终延迟（因为开启剖析器会改变内核的执行时间）。

   在额外加分部分，你可以自由尝试 `nisa.nc_transpose` 以外的其他 NKI API。请同时提交一份简短的文字说明，解释你是如何定位性能瓶颈并逐一加以解决的。

---

## Part 2：实现融合卷积与最大池化层（70 分）

现在你已经掌握了在 NeuronCore 上高效编排数据搬运的方法，是时候亲手编写一个真正的 Trainium 核心算子了。在本部分中，你的任务是实现一个同时执行**卷积**（Convolution）与**最大池化**（Max Pooling）的内核。正如我们在课堂上讨论的，这两种算子是现代卷积神经网络（Convolutional Neural Networks，CNNs）的核心构件，广泛应用于计算机视觉任务。其中一项至关重要的要求是：你的实现必须是**融合的**（Fused）——也就是说，你必须在 Trainium 片上连续完成这两步计算，而**不能**将卷积的中间结果先写回片外 HBM 再重新读入。

### 一个 NKI 分块矩阵乘法内核

回忆一下，Vector Engine 能够处理尺寸高达 `(128, 64K)` 的 SBUF 数据块；然而，Tensor Engine 对 SBUF 分块尺寸有着一套截然不同的硬件约束。假设我们希望 Tensor Engine 执行矩阵乘法 $C = A \times B$，其中 $A$ 与 $B$ 位于 SBUF，结果 $C$ 存放在 PSUM。Trainium 施加的硬件尺寸上限如下：
- **矩阵 $A$（左操作数分块）**：尺寸不得超过 `(128, 128)`。
- **矩阵 $B$（右操作数分块）**：尺寸不得超过 `(128, 512)`。
- **PSUM 中的输出分块 $C$**：尺寸上限为 `(128, 512)`。

受限于 Tensor Engine 的上述规格，在 Trainium 上对任意尺寸矩阵执行乘法时，必须对计算进行**分块**（Tiling），将其拆解为一系列针对固定尺寸分块的矩阵乘法序列（这与 Part 1 中将大向量分块以完成向量加法的思想如出一辙）。下面的示例代码改编自 [NKI 官方教程](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/tutorials)，演示了如何按照 Trainium Tensor Engine 的分块尺寸约束，以分块方式实现矩阵乘法（代码后附有逐项解析）：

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

下面逐一剖析这个计算矩阵乘法 `result = lhsT^T x rhs`（即 `A x B`）的内核组件：

- **输入张量**：
  - `lhsT` 是左操作数矩阵，但它以**转置形式**提供，形状为 `[K, M]`，其中 `K` 与 `M` 均为 128 的整数倍。
  - `rhs` 是右操作数矩阵，形状为 `[K, N]`，其中 `K` 为 128 的整数倍，`N` 为 512 的整数倍。
  - `result` 是输出矩阵，形状为 `[M, N]`。
  - 在矩阵乘法中，**收缩维度**（Contraction Dimension）指的是左矩阵的列维度与右矩阵的行维度。举例来说，设矩阵乘法 $A \times B = C$ 中，矩阵 $A$ 的形状为 `[M, N]`，矩阵 $B$ 的形状为 `[N, M]`，则结果矩阵 $C$ 的形状为 `[M, M]`；在这个乘加过程中被消去的维度（即 $A$ 的列维与 $B$ 的行维）正是收缩维度。
  - 请特别注意：在上面的 `nki_matmul_tiled_` 示例中，左矩阵以转置态传入，即 `lhsT` $= A^T$。指令 `nisa.nc_matmul` 接受 `lhsT` $= A^T$ 与 `rhs` $= B$ 作为参数，并计算返回 $A \times B$。
- **分块尺寸（Tile Dimensions）**：
  - 分块尺寸严格依据 Tensor Engine 矩阵乘法指令的硬件约束设定（详见 [nisa.nc_matmul API 文档](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/api/generated/nki.isa.nc_matmul.html)）：
    - `TILE_M`：`128` —— 对应 `M` 维度的分块大小（Stationary 操作数的最大自由维度）。
    - `TILE_K`：`128` —— 对应收缩维度 `K` 的分块大小（最大分区维度）。
    - `TILE_N`：`512` —— 对应 `N` 维度的分块大小（Moving 操作数的最大自由维度）。
- **遍历输出分块**：
  - 内核使用 `affine_range` 循环沿输出矩阵 `result` 的 `M` 与 `N` 维度遍历所有分块。
  - 对每一个形状为 `(TILE_M, TILE_N)` 的输出块，内核在 PSUM 中分配一个临时的部分和张量 `res_psum`。
- **加载输入分块**：
  - 为计算每个输出块，内核沿收缩维 `K` 依次将 `lhsT` 与 `rhs` 对应的分块加载至高速片上存储 SBUF。
  - `lhsT_tile` 加载形状为 `[TILE_K, TILE_M]` 的切片，`rhs_tile` 加载形状为 `[TILE_K, TILE_N]` 的切片。
- **执行矩阵乘法**：
  - 使用已加载到 SBUF 的输入分块调用 `nisa.nc_matmul` 执行局部矩阵乘法，并将产生的部分和持续累加到 PSUM 中的 `res_psum`。
- **回写结果**：
  - 当某个输出块对应的所有收缩维度分块全部累加完毕后，将 `res_psum` 中的结果从 PSUM 拷贝至 SBUF，并转换为目标输出数据类型 `result.dtype`。
  - 最后通过 `nisa.dma_copy` 将该输出块写回 HBM 中 `result` 张量的对应位置。

> **注意**：相比在线教程中的原版代码，我们已将 `nl.matmul()` 与 `nl.load()` / `nl.store()` 替换为底层的 `nisa.nc_matmul()` 与 `nisa.dma_copy()`，这相当于将 `nki.language` 高层接口显式降级为 `nki.isa` 指令级接口。我们强烈建议对所有计算指令都优先使用 `nki.isa` API——它的编译降级行为更具确定性，能够显著减少容易导致莫名编译报错的不可预期变换。

总而言之，这种分块矩阵乘法实现通过将大矩阵拆分为硬件兼容的 Tile 尺寸，并充分利用专用片上缓冲区（PSUM）原地累加部分和，大幅降低了访存延迟并优化了计算吞吐。你可以在 [NKI 矩阵乘法教程](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/tutorials/matrix_multiplication.html) 中进一步深入阅读。

### 卷积层概览

现在，让我们将注意力转向卷积层。回顾课堂上讲过的[卷积运算](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dnninference/slide_26)：它通过将一个滤波器（Filter）在**输入特征图**（Input Feature Map）上滑动来提取特征。在每一个滑动位置上，滤波器与与之重叠的输入区域逐元素相乘，再将所有乘积累加求和，最终得到输出特征图对应位置上的单个数值。这一机制能够有效捕捉局部空间模式以及相邻特征之间的关联。

![二维单通道卷积滑动窗口计算示意图](/assets/images/asst4/convolution.png)

实际应用中的输入特征图通常包含多个通道（Channels），例如一幅彩色图像一般包含红、绿、蓝三个 RGB 通道。此时，卷积不再仅仅对二维空间窗口做加权求和，而是同时在**二维空间区域与通道深度**上进行三维加权求和。下图展示了一个多通道卷积层的示例：对尺寸为 $32 \times 32 \times 3$（3 个 RGB 通道）的输入图像应用一个 $5 \times 5 \times 3$ 的滤波器，产出尺寸为 $28 \times 28 \times 1$ 的输出特征图。

![多通道三维卷积示意图：5×5×3 滤波器在 32×32×3 RGB 输入图像上滑动生成 28×28×1 输出特征图（来源：Stanford CS231n）](/assets/images/asst4/cs231n_convolution.png)

*来源：Stanford CS231n [Lecture 5 Slides](https://cs231n.stanford.edu/slides/2025/lecture_5.pdf)*

**如图所示，单个滤波器只会生成输出特征图的一个通道。** 为了得到多个输出通道，需要对同一输入特征图应用多个不同的滤波器。此外，每个卷积滤波器还附带一个标量**偏置**（Bias），需要加到该滤波器产生的每一个加权和结果之上。

暂不考虑偏置项时，卷积算子的输入与输出张量维度可以汇总如下：

![Conv2D 输入特征图、滤波器权重与输出特征图张量维度汇总图](/assets/images/asst4/conv2d_summary.png)

此外，标准的[卷积层](https://pytorch.org/docs/stable/generated/torch.nn.functional.conv2d.html)除了输入特征图、滤波器权重与偏置外，通常还接受填充（Padding）与步长（Stride）等超参数。不过，为了降低你的实现负担，我们*简化了本次卷积内核的约束条件*：你**只需支持步长为 1（`stride = 1`）**，并且**无需考虑填充（Padding）**——测试框架会在将输入特征图传入你的内核之前预先完成必要的填充。

### 将卷积映射为矩阵乘法

现在，我们的核心目标是将卷积算子高效地映射到 Trainium Tensor Engine 所支持的高性能矩阵运算上。为此，我们先对比卷积运算与矩阵乘法的数学表达式：

**二维卷积（Conv2D）**：

![二维卷积数学公式](/assets/images/asst4/conv2d_formula.png)

**矩阵乘法（Matrix Multiplication）**：

![矩阵乘法数学公式](/assets/images/asst4/matmul_formula.png)

在课堂上，我们曾讨论过一种将多滤波器卷积转化为**单个超大矩阵乘法**的方法（即经典 `im2col` 展开）。在这里我们同样要把卷积归约为矩阵乘法，但会采用一种**不同的归约思路**，以便在 Trainium 上获得极高的实现效率：将卷积运算表述为**一系列彼此独立的矩阵乘法之累加**。这种表述方式的直观图解如下所示。

> **注意（NOTE）**：**此处采用的 Conv → MatMul 归约方式，与课堂上为每个空间局部块（Spatial Patch）构造单独一行的大矩阵展开方式不同。**

![基于空间偏移的卷积到矩阵乘法映射示意图：对滤波器每个位置 (i, j) 将移位后的输入与对应权重切片沿输入通道维度做矩阵乘法并累加](/assets/images/asst4/conv2d_matmul_diagram.png)

在这一方法中，输入特征图的高度与宽度维度被展平（Flatten）为一个维度，使输入重塑为 `(Height × Width) × Input Channels`（或转置排布）。随后，该重塑后的输入分别与滤波器在每个空间位置 `(i, j)` 上的权重切片相乘，其中 `i` 从 `0` 遍历到 `Filter Height - 1`，`j` 从 `0` 遍历到 `Filter Width - 1`。每个滤波器切片的形状为 `Input Channels × Output Channels`，每次矩阵乘法都沿 `Input Channels` 维度进行收缩。为了使输入像素与滤波器当前位置 `(i, j)` 对齐，需要将输入按偏移量 `(i, j)` 做空间移位（Shift）。最后，将全部 `(i, j)` 位置产生的矩阵乘法结果逐项累加，即可得到完整的输出特征图。

以下是该算法的伪代码描述：

```text
- Have the input image with shape (Input Channels, Image Height * Image Width)
- Have the filter weights with shape (Filter Height, Filter Weight, Input Channels, Output Channels)
- Initialize the output to appropriate shape of (Output Channels, Output Height * Output Width)

# Iterate over the filter height
for i in range(Filter_Height):
    # Iterate over the filter width
    for j in range(Filter_Width):

        # Shift the Input tensor by (i, j) to align with the filter's current position
        input_shifted = shift(input, (i, j))

        # Perform matrix multiplication between the input and the filter slice
        # Note that this is a full matmul, without limit on input sizes
        output += matmul(transpose(weight[i,j,:,:]), input_shifted)
```

> **注意（NOTE）**：**上述代码仅仅是一份算法层面的概念描述；本次作业的真正核心，是由你设计并实现如何将该算法高效地映射到 Trainium2 硬件的片上存储与计算引擎之上！**

### 最大池化层概览

最大池化层（Max Pooling Layer）在 CNN 中常置于相邻卷积层之间，用于缩减特征图的空间尺寸。它不仅能避免特征图过大给计算与存储资源带来沉重负担，还能减少网络后续层的参数规模，从而有效缓解模型过拟合。

最大池化层的工作方式与卷积层相似，都是让一个窗口在输入特征图上沿空间维度滑动；不同之处在于，最大池化并不对重叠区域计算加权和，而是直接选取该区域内的**最大值**写入输出特征图。该操作在特征图的**每个通道上独立执行**，因此通道数保持不变。例如，一幅尺寸为 $4 \times 4$、包含 3 个 RGB 通道的输入图像经过一个 $2 \times 2$ 窗口的最大池化层后，输出为 $2 \times 2$、仍含 3 个 RGB 通道的特征图——空间宽高各缩小为原来的 $1/2$，而通道数不变。

![2×2 窗口、步长为 2 的最大池化层空间降采样示意图](/assets/images/asst4/maxpool.png)

如上图所示，标准的[最大池化层](https://pytorch.org/docs/stable/generated/torch.nn.functional.max_pool2d.html#torch.nn.functional.max_pool2d)通常会分别指定窗口尺寸与步长两个超参数。与卷积层类似，我们对你需要实现的最大池化层也做了简化约束：你的内核不再区分这两个参数，而是统一使用单一参数 `pool_size` 同时表示池化窗口大小与池化步长，且 `pool_size` **只可能取 `1` 或 `2`**。当 `pool_size == 2` 时，最大池化按上图所示的 $2 \times 2$、步长 2 执行；当 `pool_size == 1` 时，最大池化退化为无操作（No-op），输出与输入完全一致。虽然 `pool_size = 1` 乍看之下似乎没有意义，但你很快就会发现，它为你的融合算子带来了极大的灵活性。

### 融合卷积与最大池化

你需要编写一个 NKI 内核，将卷积层与最大池化层整合为单个融合算子。以下详细列出该融合层的规格与约束。

![融合 Conv2D + MaxPool 内核计算流程示意图：6×6 单通道输入经 3×3 卷积（步长 1）与 2×2 最大池化直接产生最终输出](/assets/images/asst4/fused_kernel.png)

上图演示了融合内核在一个 $6 \times 6$ 单通道输入上的计算过程：融合内核先使用单个滤波器以步长 1 执行标准卷积，紧接着在片上直接对卷积结果执行 $2 \times 2$ 最大池化，最终输出池化后的特征图。

你的融合内核接收以下四个输入参数：
- **`X`**：一个批次（Batch）的输入图像，形状为 `(Batch Size, Input Channels, Input Height, Input Width)`。保证 `Input Channels` 为 128 的整数倍。
- **`W`**：卷积滤波器权重，形状为 `(Output Channels, Input Channels, Filter Height, Filter Width)`。保证 `Filter Height == Filter Width`，且 `Output Channels` 为 128 的整数倍。此外，你可以假设**权重的总容量始终能完整放入 SBUF 中**。
- **`bias`**：卷积滤波器偏置，形状为 `(Output Channels,)`。
- **`pool_size`**：最大池化窗口尺寸与步长。保证输入尺寸、滤波器尺寸与 `pool_size` 满足整除关系，具体而言：`(Input Height - Filter Height + 1) % Pool Size == 0`（宽度同理）。请注意，当 `pool_size == 1` 时，融合内核即可作为普通卷积内核运行，从而使我们能够灵活开关最大池化功能。

你可以将关于卷积层实现的[课程幻灯片](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dnninference/slide_57)作为设计起点。参考幻灯片时请注意命名对应关系：`INPUT_DEPTH` 等价于本作业中的 `Input Channels`，`LAYER_NUM_FILTERS` 等价于 `Output Channels`。另外，本作业融合内核的输入参数维度顺序与幻灯片中略有不同，你可以像 Part 1 的 `vector_add_stream` 一样，自由调用 [NumPy reshape 方法](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html) 将输入重塑为便于计算的任何形状。我们在 `part2/conv2d_numpy.py` 中提供了卷积层与最大池化层的参考 NumPy 实现，可以帮助你理清每层的基础计算逻辑；先思考如何将这两份 NumPy 实现融合成单层算子，会是极好的设计热身。此外，推荐查阅 [NKI 官方教程](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/tutorials.html) 与 [NKI API 参考手册](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/api/index.html) 了解各类高级优化与可用指令。

> **API 提示**：[nisa.tensor_reduce(nl.max, ...)](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_reduce.html) 对实现最大池化大有帮助；[nisa.tensor_tensor](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_tensor.html)（或 `nisa.tensor_scalar`）对加上偏置 `bias` 非常有帮助。

### 你需要完成的任务

本部分你只需专注于修改 `part2/conv2d.py` 文件。我们已经提供了基础框架代码，你的任务是在函数 `fused_conv2d_maxpool` 中完成融合 Conv2D + MaxPool 内核的实现。

#### 通用实现与调优建议

- **正确性优先（Prioritize correctness）**：建议从最简单的情形起步——小尺寸图像、无偏置、无最大池化。待小图测试通过后，再将实现扩展至无法一次性装入 SBUF 的大尺寸图像；随后加入偏置加法；最后将最大池化融合进内核。在确保全部功能完全正确之后，再全力开展性能优化与冲刺额外加分（EC）。
  - 测试框架会按“由易到难”的顺序依次运行用例。此外，如果你希望先打磨出一个高性能的纯 Conv2D 内核、最后再融合 MaxPool，测试脚本默认不开启 MaxPool 测试，也支持按需启用。
- **彻底吃透算法（Understand your algorithm thoroughly）**：在敲定任何分块策略之前，务必先彻底理清上述算法所需的全部矩阵操作（乘法、空间移位、加法）。在纸上画出各个矩阵及其维度，仔细推敲如何将它们映射到 Trainium 硬件，尤其是映射到多级片上存储层次之上。
  - 你可能需要对输入数组进行预处理（例如重塑或转置）以实现更高效的访存。*提示*：如果你在思考为什么可能需要转置，请回想 NKI 矩阵乘法接口的独特之处——它的第一个输入操作数必须是转置形式。
- **严密追踪分块维度（Keep track of tile dimensions）**：既然无法一次性算出整个输出张量，你就必须决定沿输出的哪些维度进行切分。牢记 SBUF 分块的硬件限制——分区维度大小至多为 `128`，且必须位于张量的第 0 维。一旦确定了单个输出分块的形状，它反过来决定了你需要什么样的输入分块形状？换句话说，要算出这一个输出分块，需要读取 `X` 与 `W` 的哪一部分子集？
- **以数据局部性为核心编排循环顺序（Order the loops while keeping data locality in mind）**：你需要编写的 `for` 循环来自多个维度——算法定义的滤波器高度与宽度、分块矩阵乘法以及批次（Batch）。
  - 梳理出所有循环后，一个推荐的首要目标是合理安排循环嵌套次序，使得每个输出分块的中间累加结果**始终停留在 PSUM 中**，直至该分块的全部计算彻底完成。这样可以确保 SBUF 中输出数组的每个元素只需写入一次，极大改善输出局部性（当然，其他架构策略也有可能达到相近的性能）。
  - 确立好输出驻留结构后，再进一步调整其余外层循环的顺序以最大化输入数据的片上复用。如果拿不准哪种访问模式更优，不妨动手实测不同方案并分析其背后的硬件原因！
- **借助剖析器指导性能调优（Use the profiler to guide performance tuning）**：内核跑通正确性后，通常仍需深度调优才能拿满性能分或额外加分。此时 `neuron-profile` 是你最得力的助手：在时间轴上寻找 Tensor Engine 处于空闲状态或利用率低下的大片空窗期，重构代码以压缩这些低效区间的耗时。
  - 回顾 Part 1 中优化向量加法内核（以及如果你挑战了转置内核 EC）的经验，同样会带来重要启发。

#### 测试方法

请使用我们提供的测试框架脚本验证你的实现。进入 `part2/` 目录并运行：

```bash
python3 test_harness.py
```

若要同时检查融合最大池化后的 Conv2D 内核的正确性与性能，请在命令中添加 `--test_maxpool` 标志：

```bash
python3 test_harness.py --test_maxpool
```

测试脚本会先执行正确性验证，全部通过后再运行性能评估。要获得满分性能成绩，你的内核必须在保证结果正确的前提下，达到参考内核执行时间的 **120% 以内**。测试框架会分别以 `float32` 和 `float16` 两种输入数据类型调用你的内核，其中 **`float16` 的性能要求更为严格**——编写内核时请务必兼顾两种精度！

请注意，正式评测性能时**不会**开启 `--profile` 标志（开启剖析会略微改变执行时间），以保证测量条件与性能阈值设定时完全一致。

#### 实验报告与性能剖析

学生必须提交一份实验报告，简要阐述内核的设计与实现思路，并说明性能优化的具体过程。同时，你必须对自己的内核进行性能剖析，汇报在 **`float16`** 与 **`float32`** 两种数据类型下测得的 **MFU**（Model FLOPs Utilization，模型浮点算力利用率）。你可以通过为测试脚本传入 `--profile <profile_name>` 参数来捕获执行轨迹，随后运行：

```bash
neuron-profile view -n [profile_name].neff -s [profile_name].ntff
```

> **提示（TIP）**：打开剖析器界面时，你可能会看到一些关于缺失基准测试参数的警告提示。此处你唯一需要读取并提交的指标是 MFU 数值——如下图所示，只需将鼠标悬停在 GUI 中 `Estimated MFU` 区域的 `Cumulative Utilization` 曲线上即可查看（请务必读取曲线**最末端**处的 MFU 数值）。

![neuron-profile GUI 中读取 Estimated MFU 的示意图：将鼠标悬停于 Cumulative Utilization 曲线末端获取最终 MFU 值](/assets/images/asst4/mfu.png)

### NKI 编程实用技巧（Tips on Using NKI）

- **在以下场景中优先使用 `nki.isa` 底层 API**：
  - 所有计算操作：
    - 使用 `nisa.nc_matmul` 替代 `nl.matmul`；
    - 使用 `nisa.tensor_scalar(op=nl.add, ...)`（或 `nisa.tensor_tensor`）替代 `nl.add`。
  - 数据搬运优先使用 `nisa.dma_copy()` 替代 `nl.load()` / `nl.store()`。
  - 调用 `nisa` 计算指令时，操作符参数必须仅传入 `op=nl.*` 枚举值（例如，切勿传入 Python 标准库的 `op=math.sin`）。
- **避免使用嵌套函数**：所有函数都应定义在模块顶层（Module Level）。
- **使用 CPU 仿真器进行调试**：运行测试脚本时加上 `--simulate` 标志，会将你的内核包裹在 `nki.simulate_kernel()` 中运行（详见 [nki.simulate_kernel 文档](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.simulate_kernel.html#nki.simulate_kernel)）。在仿真模式下，你可以在内核中插入 `nl.device_print(str, tensor)` 来打印设备张量的中间值。但请注意，CPU 仿真与真机执行之间**可能存在**细微行为差异；如果对某个结果存疑，建议通过直接返回中间张量的方式在真机上进行排查。
- **谨慎处理张量原地修改与重新赋值**：部分 `nisa` API 直接接受目标张量 `dst` 作为参数（例如 `nisa.dma_copy(src=..., dst=...)`）；而另一些 API 则通过返回值产出结果张量，若要修改已有张量需格外注意写法（未来的 NKI 版本将统一为所有 ISA API 接受 `dst` 参数）。例如：
  - `x_sbuf = nl.zeros(shape=hbm_tensor.shape, buffer=nl.sbuf)`（分配数组）
  - `nisa.dma_copy(src=hbm_tensor, dst=x_sbuf)`（原地拷贝写入该数组）
  - 特别是如果你选择使用 `nl.load(...)`，`x = nl.load(...)`（创建一个新数组并重绑定变量名）与 `x[...] = nl.load(...)`（原地修改既有数组的内容）具有完全不同的语义。
- **避免使用 Block Dimension**：块维度纯属软件层抽象，不影响底层硬件执行（如果你不了解它，完全无需担心）。请将其展开放入自由维度，或改用张量列表。详见 [Block Dimension 迁移指南](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.26.0/general/nki/nki_block_dimension_migration_guide.html#nki-block-dimension-migration-guide)。
- **张量索引规范**：优先使用整数切片（Integer Slicing）；需要更复杂的索引时使用 [nl.mgrid](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.language.mgrid.html)。**严禁使用嵌套切片或嵌套 `mgrid`**（例如 `t[0:128, 128:256][0:64, 0:64]`），也**严禁使用 `nl.arange()`**。

---

## 额外加分（Extra Credit）

请再次在小尺寸图像上运行 `neuron-profile`。小尺寸图像与大尺寸图像之间的 MFU 是否存在明显差异？如果存在，你该如何针对小尺寸图像优化你的融合卷积层？（一个非常有用的硬件提示：**只要满足 PSUM 的硬件约束，`nisa.nc_matmul` 的 `moving` 参数可以接受超过二维（`>2D`）的张量！**）

能够达到小尺寸图像（更为严格的）性能目标的解决方案，最多可获得 **5 分额外加分**。你的实验报告必须清晰地阐明你的优化思路以及所采取的具体优化步骤。

---

## 评分标准（Grading Guidelines）

在**正确性测试**中，我们使用两类图像：第一类是尺寸为 $32 \times 16$ 的**小图像**；第二类是尺寸为 $224 \times 224$ 的**大图像**（其体积超出 SBUF 容量，无法一次性全部装入片上）。你的代码**必须通过全部正确性测试**，才有资格获得后续的性能分数。

在**性能测试**中，我们将在不同配置下将你的内核与参考内核进行对比：分别覆盖“无 MaxPool / 含 MaxPool”以及 “`float16` / `float32` 精度”。

作为过渡目标，我们在评测中引入了未充分优化版参考内核的**宽松延迟阈值**（Relaxed Latency）：如果你的内核 p99 延迟处于宽松阈值的 **120% 以内**，将获得该项性能分数的 **95%**；如果 p99 延迟处于优化版参考内核延迟的 **120% 以内**，则获得该项 **100% 满分**。

额外加分（EC）部分仅设单一性能门槛，即优化参考延迟的 **120% 以内**。

### 性能延迟硬性门槛汇总（提取自 `part2/test_harness.py`）

| 数据精度（`dtype`） | 图像尺寸（$H \times W$） | 通道与卷积核配置 | 宽松阈值（95% 性能分） | 优化阈值（100% 满分 / EC 门槛） |
| :--- | :--- | :--- | ---: | ---: |
| `float32` | $224 \times 224$ | $C_{\text{in}}=256, C_{\text{out}}=256, 3 \times 3$ | $\le 4964\,\mu\text{s}$ | $\le 4596\,\mu\text{s}$ |
| `float16` | $224 \times 224$ | $C_{\text{in}}=256, C_{\text{out}}=256, 3 \times 3$ | $\le 1365\,\mu\text{s}$ | $\le 1002\,\mu\text{s}$ |
| `float32` | $32 \times 16$（EC） | $C_{\text{in}}=256, C_{\text{out}}=256, 3 \times 3$ | $\le 110\,\mu\text{s}$ | $\le 110\,\mu\text{s}$ |
| `float16` | $32 \times 16$（EC） | $C_{\text{in}}=256, C_{\text{out}}=256, 3 \times 3$ | $\le 84\,\mu\text{s}$ | $\le 84\,\mu\text{s}$ |

### 分值构成明细（满分 100 分 + 6 分 EC）

- **实验报告（Write Up）：30 分**
  - Part 1 问题与剖析回答：20 分
  - Part 2 实现说明、优化总结与 MFU 报告：10 分
- **矩阵转置内核正确性：10 分（+ 1 分性能 EC）**
- **融合卷积-最大池化内核正确性：10 分**
  - 小尺寸图像（Small Images）：2.5 分
  - 大尺寸图像（Large Images）：2.5 分
  - 偏置加法（Bias Addition）：2.5 分
  - 最大池化（Max Pool）：2.5 分
- **融合卷积-最大池化内核性能：50 分（+ 5 分 EC）**
  - 无 MaxPool（`float16`）：17.5 分
  - 无 MaxPool（`float32`）：17.5 分
  - 含 MaxPool（`float16`）：7.5 分
  - 含 MaxPool（`float32`）：7.5 分
  - 小尺寸图像无 MaxPool（`float16`）：1.25 分 EC
  - 小尺寸图像无 MaxPool（`float32`）：1.25 分 EC
  - 小尺寸图像含 MaxPool（`float16`）：1.25 分 EC
  - 小尺寸图像含 MaxPool（`float32`）：1.25 分 EC

---

## 提交说明（Hand-in Instructions）

请通过 Gradescope 提交你的作业成果。如果你与搭档合作完成，请务必在 Gradescope 提交页面关联（Tag）你的搭档。

1. **请将实验报告保存为 `writeup.pdf` 并上传提交。**
2. **请运行 `sh create_submission.sh` 生成代码压缩包 `asst4.tar.gz` 并提交至 Gradescope。** 若运行脚本时报错 `'Permission denied'`，请先执行 `chmod +x create_submission.sh` 赋予执行权限后再重试。提交前请务必再次核对生成的 `asst4.tar.gz` 压缩包中完整包含以下两个文件：
   - `part1/kernels.py`：包含你在 Part 1 中实现的矩阵转置内核；
   - `part2/conv2d.py`：包含你在 Part 2 中实现的融合 Conv2D + MaxPool 内核。

---

## 附录：官方完整初始代码清单（Official Starter Code）

以下逐字保留官方仓库 `stanford-cs149/asst4-trainium2` 中的 5 个核心 Python 源码文件，便于离线对照与精读。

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
