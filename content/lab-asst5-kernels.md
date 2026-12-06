本页为 Stanford CS149（Parallel Computing）官方压轴编程实验 **Assignment 5: Write a Fast Kernel**（`asst5-kernels`；原版截止时间：12 月 4 日周四 23:59，**不可使用任何延期天数 / NO late days**；基础满分 **100 分**，卓越成果可获最高 **110 分**）的完整中文精译与官方核心源码全量走读。全篇严格忠实于上游总览 `README.md` 与全部 5 道候选 GPU / AI 算子题规范（**Multi-channel Histogram**、**1D Occupancy Decoder Cross-Attention**、**FlashAttention**、**3D Heat Equation – RK4 Benchmark**、**SwiGLU**），并逐字保留官方评测框架（`eval.py`、`utils.py`）与各题参考实现及模板源码。如需结合架构图解与优化路径拆解，可配合 **[交互精学版 →](../guide/lab-asst5-kernels/)** 以及前置课程 **[Lecture 07：GPU 架构与 CUDA](../lec07-gpuarch/)**、**[Lecture 10：硬件专用化与 AI 芯片](../lec10-accelerators/)**、**[Lecture 11：专用 AI 硬件编程模型](../lec11-proghardware/)** 与 **[Lecture 13：AI 自动性能与编译优化](../lec13-aiperfopt/)** 一同研读。

---

## 作业总览（Overview）

> **截止时间**：12 月 4 日（周四）23:59（请注意：本作业**不可使用任何延期天数 / NO late days**）。  
> **分值**：总计 100 分（表现卓越者最高可获 110 分）。

本次作业是一项开放式（open-ended）性能优化任务，与你在 CS149 此前完成的编程作业有所不同。请将其视为一个**精炼版课程期末项目**：课程组对工作量做了合理校准，投入约 **2 个晚上**的时间即可取得不错的成绩；与此同时，我们也预留了充足的纵深空间，让真正希望钻研到底的团队可以投入大量精力，在**现代高端 GPU 上打磨出极速代码实现**。

本作业不设单一固定任务，也不以某个硬性绝对性能指标决定最终成绩。相反，我们提供了一组与 AI 及科学计算相关的候选内核（所有内核均附带 PyTorch 基线实现），要求你从中任选**一个（或多个）**，针对 **NVIDIA H100 GPU** 构建高性能优化实现。为了增加趣味性，也为了方便你追踪自己的方案在全班中的位置，课程组为每个内核都开设了**班级排行榜（Class Leaderboard）**，你可以随时查看自己的实现与同学们的速度对比！

概括而言，在本次作业中：

- **自选优化算法**：你可以自行挑选想要优化的算法（各候选题目详情见下文）。
- **目标硬件平台**：你的代码将在课程组托管的 **H100 GPU** 上运行；若团队在 PA4（见 **[Asst 4：AWS Trainium2 NKI](../lab-asst4-trainium2/)**）中仍有剩余云算力额度，也欢迎改为在 **Trainium** 上优化这些算法（不过 Trainium 不设班级排行榜）。
- **编程框架任选**：你可以直接用原生 **CUDA** 编写代码，也可以选用 [Triton](https://triton-lang.org/main/index.html) 或 [TileLang](https://tilelang.com/)——这两种现代 AI 编程框架均提供了面向分块（tile-based）抽象的算子编写方式。
- **允许使用大语言模型辅助**：**允许以任意方式使用 [Stanford AI Playground](https://uit.stanford.edu/service/aiplayground) 中可访问的任何大语言模型（LLM）来协助完成本作业**——例如借助 LLM 编写代码、解读性能剖析器（Profiler）输出的指标以决定下一步优化方向等。
- **以工作日志为核心的评分机制**：取得某个分数段并不绑定特定的绝对运行时间——事实上，我们期待部分团队（尤其是在 LLM 的助力下）能够大幅超越某些业界顶尖实现。你的最终成绩将由教学团队评估你提交的**工作日志**（Work Log）来决定，日志需完整阐述你在优化过程中为了抵达最终（最快）结果所做的一系列技术抉择。工作日志的具体要求见本文后半部分。

总体而言，本次作业旨在让你演练贴近工业界真实场景的开放式性能工程（performance engineering）：在没有一个高速官方参考实现作为追赶靶标的情况下，依靠测量数据与体系结构原理持续令程序跑得更快。

---

## 可选内核列表（The Available Kernels）

课程组精选了以下 5 个内核作为本次项目的候选题目，你可以任选其中一个或多个进行优化。你也可以在班级排行榜上查看全班最优实现的性能表现（排行榜链接请查阅课程 Ed 帖子 `#870`）。

| 题目目录 | 算子名称 | 核心计算与瓶颈特征 |
| :--- | :--- | :--- |
| `problems/histogram` | **Multi-channel Histogram** | 多通道整数直方图统计；直面全局原子操作竞争（atomic contention）、共享内存私有化与合并访存优化 |
| `problems/1d-occupancy-decoder` | **1D Occupancy Decoder Cross-Attention** | 源自 Roblox 开源 Cube3D 的三维网格占据解码器；极端非对称序列长度（250k Queries × 1024 Latents）与多算子端到端融合 |
| `problems/flashattention` | **FlashAttention** | 标准 FP16 多头精确自注意力；HBM 内存墙突破、片上 SRAM 分块（Tiling）、核函数融合与 Online Softmax |
| `problems/rk4` | **3D Heat Equation – RK4 Benchmark** | 三维热传导方程 8 阶精度 25 点中心有限差分模板与经典四阶龙格-库塔（RK4）时间积分；科学计算高阶 Stencil 访存复用与时间步融合 |
| `problems/swiglu` | **SwiGLU** | 现代大语言模型核心门控线性单元激活算子；双 GEMM 融合、偏置加法与 Swish 逐元素非线性融合 |

---

## 评分标准（Grading）

本次作业将综合考量**投入深度**（effort）与**优化成效**（success）进行评定：

- **80 分**：投入了较为基础的工作量，但工作日志体现了运用课程概念开展若干步性能优化的证据，并取得了一定的加速效果。
- **95 分**：投入扎实，工作日志充分证明能够运用课程概念解读运行时间与 Profiler 剖析结果，并有理有据地论证测量数据为何指向下一步优化动作；同时展示出对一组合理优化选项的系统探索。较出色的最终实测性能同样可以作为扎实工作的佐证。
- **95–110 分**：在完全满足 95 分档要求的基础上，更进一步取得了令人印象深刻的突破性成果。达到 100 分通常意味着在排行榜上斩获高排名；超过 100 分的额外加分将视具体亮点逐案评定（Impress us, and you'll get rewarded!）。

> **说明**：尽管上述评分细则的保底档位写为 80 分，但若教学团队认为提交内容未达到最低工作量门槛，保留给出更低分数的权利。

---

## 环境配置与作业队列使用指南（Setup and Job Queue Usage Guide）

在本次作业中，你无需自行在云端租用并维护 GPU 实例；相反，你在本地编写代码后，将其提交至课程组管理的 **H100 作业队列**中执行。作业运行完毕后，系统会返回控制台日志、性能基准数据，以及一份（可选的）**性能剖析报告（Profile Report）**，记录关键硬件性能统计指标，用以指导你的后续优化决策。

以下指南将带你按顺序完成 `popcorn-cli`（向作业队列提交任务的命令行工具）安装、SUNet 用户名一次性注册、可选的本地开发测试以及远程作业与排行榜提交，确保你的工作流在课程托管环境与本地 GPU 机器上都能顺畅运行。

### 第 1 步：安装 `popcorn-cli`

#### 方案 1：使用预编译二进制文件（推荐）

1. 在本作业仓库的 `binary/` 目录中下载适用于你当前平台的最新预编译发布包；
2. 解压压缩包；
3. 将解压得到的可执行二进制文件移动至系统 `PATH` 环境变量所包含的目录中。

#### 方案 2：从源码编译

以下命令以 Stanford Myth 机器为例，在本地机器上的编译流程基本一致：

1. 安装 Rust 工具链：

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

2. 编译 `popcorn-cli`：

```bash
cd asst5-kernel && ./build.sh
```

### 第 2 步：配置服务器连接环境变量

为了连接课程提交服务器，你需要配置相应的环境变量。请查阅 Ed 帖子 `#849`（关于 Assignment 5 发布的公告）获取 `setup.sh` 脚本，并执行：

```bash
bash setup.sh
```

### 第 3 步：注册并获取 Token（仅需运行一次）

为了将成绩提交至班级排行榜，系统需要识别你的身份。课程组建议每个团队起一个风趣幽默（但符合职场礼仪）的队名，用于在排行榜上展示成绩。请使用你的 SUNet ID 和心仪的排行榜昵称完成注册：

```bash
popcorn-cli register --sunet-id <your_sunet_id> --nickname <your_unique_nickname_in_leaderboard>
```

注册生成的 Token、SUNet ID 与队名将保存在 `~/.popcorn.yaml` 中，后续提交任务时客户端会自动使用该 Token 验证身份。

> **重要提示**：
> - 请将 `<your_sunet_id>` 替换为你的真实 SUNet ID，将 `<your_nickname_in_leaderboard>` 替换为你期望在排行榜上显示的队名；
> - 队名一旦注册**无法修改**（请认真构思你的团队品牌）。若使用同一个 SUNet ID 再次尝试注册，服务器仍只会返回你最初注册的队名。

### 第 4 步：开发你的内核方案

每道题目都在 `problems/` 目录下拥有独立文件夹，内含 `templates/` 与 `test_cases/` 子目录。其中 `templates/template.py` 提供了 Python 提交示例，而 `templates/template.cu` 提供了原生 CUDA 提交示例。

#### 使用 Python / Triton / TileLang 编写

如果你选择使用 Python 编写方案，请在对应题目目录下创建 `submission.py`，并严格遵循 `templates/template.py` 中定义的 `custom_kernel` 接口规范。

课程作业队列的运行环境已预装 [Triton](https://triton-lang.org/main/index.html)（`triton 3.5.1`）与 [TileLang](https://tilelang.com/)（`tilelang 0.1.6.post2`），你可以自由使用这两种现代领域特定框架来编写高性能 AI 内核。

#### 使用原生 CUDA 编写

如果你希望直接用 CUDA C++ 编写方案，请在对应题目目录下创建 `submission.cu`，并遵循 `templates/template.cu` 给出的代码骨架与函数签名。用于连接 PyTorch 的绑定脚本位于对应题目目录的 `wrap_cuda_submission.py` 中。

> **重要提示**：由于远程 H100 作业队列仅接受 `submission.py` 作为提交入口，在通过 `popcorn-cli` 提交或在本地使用 `eval.py` 运行之前，你**必须**先执行以下命令，将 `submission.cu` 包装为通过 `torch.utils.cpp_extension.load_inline` 编译并链接至 PyTorch 的 `submission.py`：
>
> ```bash
> python wrap_cuda_submission.py <SUNet ID>
> ```

#### 在本地 GPU 机器上开发（可选）

**如果你不打算在本地 GPU 上运行代码，可直接跳过本小节。**

你可以只在本地编辑代码并直接提交到远程 H100 队列，也可以在任意支持 CUDA 的 NVIDIA GPU 机器（例如，如果你在 PA 中还有剩余 AWS 额度，可以使用搭载 NVIDIA L4 GPU 的 AWS `g6.xlarge`）上进行本地开发与测试。但请务必注意：在其他 GPU 上进行的本地开发仅应用于**功能正确性验证与思路探索**；你最终必须针对 **H100** 进行性能调优，并基于 H100 的实测结果撰写分析报告。正如本课程反复强调的：针对某一代处理器最优的架构决策，换到另一款处理器上未必最优——如果你大部分时间都在较小规格的 GPU 上开发，请务必对此保持警惕。

以下是在 `g6.xlarge` 实例配合 `Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.8 (Ubuntu 24.04)` 镜像下搭建本地开发环境的示例步骤：

1. 激活预装 PyTorch 的 Python 环境并配置 `PYTHONPATH`：

```bash
source /opt/pytorch/bin/activate # Activate the environment with PyTorch.
export PYTHONPATH="<path-to-asst5>/problems:$PYTHONPATH"
```

2. 进入对应题目目录（如 `problems/<fd/swiglu/histogram>`），运行本地评测脚本：

```bash
python ../eval.py <test/benchmark/profile> test_cases/test.txt
```

`test.txt` 可按约定格式修改为你想测试的任意张量形状；远程正式评测与基准测试将仅针对固定的一组形状执行。

3. 若启用 `profile` 选项，`eval.py` 会调用 `ncu`（NVIDIA Nsight Compute CLI）与 `ncu_report` Python 包。`ncu` 需要操作系统授予访问 GPU 性能计数器的权限（仅需配置一次，详见 NVIDIA 官方文档 [ERR_NVGPUCTRPERM — Enable access for all users](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)）。示例命令如下：

```bash
cd /etc/modprobe.d
sudo vim ncu-permission.conf
# 在 vim 中写入以下内容：
options nvidia NVreg_RestrictProfilingToAdminUsers=0
sudo reboot # 重启系统使内核驱动参数生效
```

4. 随后定位 CUDA 安装目录中的 `nsight-compute` 文件夹，将其 Python 扩展目录加入 `PYTHONPATH` 以供 `eval.py` 导入 `ncu_report`：

```bash
export PYTHONPATH="/usr/local/cuda-12.9/nsight-compute-2025.2.1/extras/python:$PYTHONPATH"
```

5. 如果在使用内联 CUDA 编译并运行 `eval.py` 时遇到类似 `libstdc++.so.6: version 'GLIBCXX_3.4.20' not found` 的动态库错误，请先设置 `LD_PRELOAD`：

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
```

6. 如果 `popcorn-cli` 未自动添加到 `PATH`，可执行：

```bash
sudo chown ubuntu:ubuntu ~/.bashrc
export PATH="<path_to_asst/target/release>:$PATH"
```

### 第 5 步：提交你的方案（Submit Your Solution）

#### 提交命令格式

```bash
popcorn-cli submit --leaderboard <leaderboard_name> --mode <mode> <path_to_submission.py>
```

#### 命令行参数与选项说明

- `--leaderboard`：要提交的目标班级排行榜名称（每道题各自独立）。
- `--mode`：提交运行模式（四选一）：
  - `test`：验证数值正确性（不计入排行榜）；
  - `benchmark`：测量运行耗时（不计入排行榜）；
  - `leaderboard`：测量耗时并将结果正式提交至班级排行榜；
  - `profile`：剖析内核性能并返回指标摘要（完整的 `.ncu-rep` 剖析文件会作为可下载产物附在作业运行页面链接中）。
- `--output`：（可选）指定输出文件路径，将返回的终端打印结果保存至文件而非直接输出到屏幕。

执行提交命令后，终端会打印对应的作业页面链接，你可以打开该页面查看完整运行日志，以及在 `profile` 模式下生成的 `.ncu-rep` 文件。

#### 查看性能剖析结果（Viewing Profiling Results）

启用 `profile` 模式后，系统会生成一份性能剖析统计摘要，汇总若干有助于指导优化决策的关键硬件指标（注：对于 `rk4` 题目，剖析摘要仅报告前 20 个内核）。例如，下方是一份典型的剖析摘要，它表明该内核目前还远未充分利用 GPU 的硬件潜力（请思考：**为什么？**）：

```text
  NCU Report:
  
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

> **剖析提示**：在上面这份报告中，`Compute_Throughput`（18.45%）、`SM_Busy`（31.12%）与 `DRAM_Throughput`（4.45%）全部偏低，同时单次核函数耗时仅 `7.10 us` 且 `L2_to_SHMEM_Traffic` 为 `0.00 B`——既未吃满算力也未打满显存带宽，往往指向并行度不足（波次尾部效应 / Grid 过小）、内存访问延迟未能隐藏，或核函数粒度过细、缺乏共享内存复用与融合。

当通过 `popcorn-cli` 使用 `--mode profile` 提交时，GitHub Actions 作业页面会保留完整的 `.ncu-rep` 文件。你可以在本地安装 [NVIDIA Nsight Compute](https://developer.nvidia.com/tools-overview/nsight-compute/get-started) 并用其交互式图形界面（GUI）打开 `.ncu-rep` 文件，逐行分析 Roofline、Warp Stall 原因、指令混合比与内存事务细节。

### 第 6 步：查看排行榜

使用 `--mode leaderboard` 提交后，即可通过 Ed 上公布的班级排行榜链接查看你的实时成绩与排名。

---

## 提交产物要求：工作日志（The Work Log）

本次作业的核心目标，是通过拿过一段对你而言全新的算子代码并将其性能一步步优化至远超初始基线，来展现你对 CS149 课程原理的融会贯通。证明这一点并不靠死磕某个固定性能数字，而是靠竭尽全力并清晰呈现你的思考与推理过程。因此，我们要求你提交的成果包含**优化路径上若干个关键阶段的代码版本**，以及一份**详述每一步决策逻辑的书面工作日志**。

本课程的一条核心原则，是在代码优化中坚持**数据驱动决策（data-driven decision making）**。换言之，性能优化是一个不断循环的迭代闭环：

1. **运行**当前版本的代码；
2. **测量**其运行时间（并借助 Profiler 采集计算利用率与各级存储带宽利用率等统计指标）；
3. **提出假设**：结合你对代码结构的理解（数据依赖在哪？访存模式如何？）以及实测数据，推断怎样才能让代码跑得更快（**提升并行度、减少访存流量、隐藏访存延迟、缓解资源竞争**）；
4. **验证改动**：修改代码以检验假设是否成立，确认程序是否真正获得了加速。

> **注**：本作业允许借助 LLM 来协助完成上述第 3 步与第 4 步——也就是说，具体写改动或分析报告的未必全是你亲自动手，也可能是你通过精心设计的提示词（prompt）驱动 LLM 协作完成。

因此，你的工作日志应当按时间顺序组织为一系列清晰演进的步骤：

### 工作日志第 1 部分：你的优化步骤（The Steps You Took）

对于每一个关键优化步骤，请清楚回答以下六个问题：

- **当前代码结构**：本步的代码是如何组织的？（除了附上对应源码文件外，请在报告中从较高抽象层次概括其设计，例如：*“我们将最外层循环分块并映射到 CUDA 线程块（Thread Block），最内层循环则并行分配给线程块内的各个线程”*）；
- **实测性能**：本步代码的实际性能如何？（请务必在报告中明确写出具体运行时间）；
- **观测指标**：你针对当前代码测量并查看了哪些其他 Profiler 统计指标？
- **测量结论**：从这些实测数据中，你得出了什么结论？
- **瓶颈假设**：你认为限制当前性能的根因是什么（或还有哪类优化空间）？你是如何推导出这一假设的？
- **下一步设计**：基于上述假设，下一步应该如何改造代码结构？

当然，我们不需要你把每一次细枝末节的试错或每一行微小修改都流水账般记录下来。请自行判断整个优化历程中哪些里程碑步骤最为重要，重点阐述这些关键跃迁即可。你可以参考自己在 PA2、PA3、PA4 的助教答疑时间（Office Hours）里与助教（CA）讨论设计方案时的粒度——那正是本报告最理想的抽象层次。

### 工作日志第 2 部分：说明停止优化的理由（Explain why you stopped）

**最后，请在工作日志结尾清晰解释你为何在当前版本停下了优化脚步。** 你当然可能因为觉得已经投入了足够精力或临近截止时间而停止；但也有团队会依据 Profiler 数据分析得出“已逼近硬件极限、剩余优化空间微乎其微”的结论。如果你是基于性能数据做出停止决策的，请详细说明你的定量判断过程。

### 工作日志第 3 部分：LLM 是否带来了帮助？（Did using LLMs help?）

在本作业中，我们鼓励使用 LLM 加速你的开发流程。如果你借助了 LLM，请反思并总结你的使用方式：是用它直接编写代码、头脑风暴优化思路，还是解读 Profiler 指标？请结合真实体验评价 LLM 助手是否真正帮到了你。

> **特别提示**：完全有可能出现这样一种情况——某个 LLM 仅凭一句简单的提示词（例如“针对 H100 优化这段代码”）就直接给出了一个性能极高的方案（课程组并未测试 [Stanford AI Playground](https://uit.stanford.edu/service/aiplayground) 中的所有模型，也未尝试打磨高级提示词）。但即便如此，你依然必须在工作日志中透彻解释该方案的演进与高效原理，以及你为何判断难以进一步提速。如果你真的遇到“LLM 第一轮就一步到位给出惊艳方案且你看不到继续优化空间”的情形，完全没关系——请直接联系教学团队沟通后续方案（例如尝试挑战第二道题目）。
>
> **同样需要明确的是**：以巧妙的方式通过多轮人机协同“氛围编程（vibe-coding）”，或通过一系列严谨的提示工程（prompt engineering）步骤迭代逼近高性能实现，同样是非常出色的完成路径。只要在工作日志中如实记录你的思考脉络与具体操作即可——例如，不妨把每一步发送给 LLM 的提示词一并附在日志中。

### 具体提交打包要求（Specific Handin Instructions）

请将全部提交材料打包为**单个 `.zip` 压缩包**，内含：

- `handin.pdf`：完整的工作日志报告；
- 报告中所描述各关键优化步骤对应的一系列源码文件。

### 致谢（Acknowledgments）

本作业的远程队列与评测基础设施依托于 GPU Mode 开源社区的 [Popcorn-CLI](https://github.com/gpu-mode/popcorn-cli) 与 [kernelbot](https://github.com/gpu-mode/kernelbot)。谨向 GPU Mode 社区的开源贡献致以诚挚谢意。

---

## 评测框架与核心工具源码走读（`eval.py` 与 `utils.py`）

全部 5 道题目共享同一套位于 `problems/` 下的官方评测调度器 `eval.py` 与辅助校验库 `utils.py`。研读这两份核心源码能帮助你准确把握远程 H100 队列的计时边界、数值容差与 NCU 指标采集口径：

- **独立子进程测试与 30 秒超时**：`eval.py` 使用 `multiprocessing.get_context('spawn')` 启动独立工作进程运行测试；单次测试前克隆输入以防就地修改（in-place mutation）污染参考校验，超时阈值为 30 秒。
- **冷缓存精确 GPU 计时**：每次基准运行前均调用 `clear_l2_cache()`（向一块 `32 × 1024 × 1024 × 8 B = 256 MB` 的显存缓冲区写入常量，远超 H100 的 50 MB L2 Cache），强制将所有输入张量驱逐回 HBM，再使用 `torch.cuda.Event(enable_timing=True)` 测量纯 GPU 耗时。
- **自适应重复停止条件**：先执行预热（warm up），随后最多重复 100 次（至少 3 次），只要均值相对标准误差低于 `0.1%`、累计核函数耗时超过 `max_time_ns`（`10e9`），或墙钟时间超过 120 秒即停止。
- **13 项 NCU 硬件指标解析**：`parse_ncu_report()` 直接加载 `.ncu-rep` 文件，自动提取 `Duration`、`Compute_Throughput`、`SM_Busy`、L1/L2/DRAM 吞吐与命中率以及 DRAM 读写与各级总线流量（包含异步拷入共享内存 `ldgsts` 的 `L2_to_SHMEM_Traffic`）。

### `problems/eval.py`

```python
import gc
import base64
import dataclasses
import multiprocessing
import re
import time
import os
import sys
import math
from pathlib import Path
from typing import Any, Optional

import torch.cuda

from utils import set_seed, clear_l2_cache
try:
    from task import TestSpec
except ImportError:
    TestSpec = dict

from reference import check_implementation, generate_input


class PopcornOutput:
    def __init__(self, fd: int):
        self.file = os.fdopen(fd, 'w')
        os.set_inheritable(fd, False)
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.file.close()
    
    def print(self, *args, **kwargs):
        print(*args, **kwargs, file=self.file, flush=True)
    
    def log(self, key, value):
        self.print(f"{key}: {value}")


@dataclasses.dataclass
class TestCase:
    args: dict
    spec: str


def _combine(a: int, b: int) -> int:
    # combine two integers into one:
    # we need this to generate a secret seed based on the test-level seed and
    # the global secret seed.
    # the test-level seeds are public knowledge, and typically relatively small numbers,
    # so we need to make sure they don't provide any useful info for the full seed.
    # This Cantor construction ensures that if the secret seed is a large number,
    # then so is the overall seed.
    return int(a + (a+b)*(a+b+1)//2)


def get_test_cases(file_name: str, seed: Optional[int]) -> list[TestCase]:
    try:
        content = Path(file_name).read_text()
    except Exception as E:
        print(f"Could not open test file`{file_name}`: {E}", file=sys.stderr)
        exit(113)

    tests = []
    lines = content.splitlines()
    match = r"\s*([a-zA-Z_][a-zA-Z0-9_]*):\s*([a-zA-Z_][a-zA-Z0-9_]*|[+-]?[0-9]+)\s*"
    for line in lines:
        parts = line.split(";")
        case = {}
        for part in parts:
            matched = re.match(match, part)
            if not re.fullmatch(match, part):
                print(f"invalid test case: '{line}': '{part}'", file=sys.stderr)
                exit(113)
            key = matched[1]
            val = matched[2]
            try:
                val = int(val)
            except ValueError:
                pass

            case[key] = val
        tests.append(TestCase(spec=line, args=case))

    if seed is not None:
        for test in tests:
            if "seed" in test.args:
                test.args["seed"] = _combine(test.args["seed"], seed)

    return tests


@dataclasses.dataclass
class Stats:
    runs: int
    mean: float
    std: float
    err: float
    best: float
    worst: float


def calculate_stats(durations: list[int]):
    """
    Calculate statistical data from a list of durations.

    @param durations: A list of durations in nanoseconds.
    @return: A Stats object containing the number of runs, mean, standard deviation, error, best, and worst durations.
    """
    runs = len(durations)
    total = sum(durations)
    best = min(durations)
    worst = max(durations)

    avg = total / runs
    variance = sum(map(lambda x: (x - avg)**2, durations))
    std = math.sqrt(variance / (runs - 1))
    err = std / math.sqrt(runs)

    return Stats(runs=runs, mean=avg, std=std, err=err, best=float(best),
                 worst=float(worst))


def _clone_data(data):
    """
    Recursively goes through data and clones all tensors.
    """
    if isinstance(data, tuple):
        return tuple(_clone_data(x) for x in data)
    elif isinstance(data, list):
        return [_clone_data(x) for x in data]
    elif isinstance(data, dict):
        return {k: _clone_data(v) for k, v in data.items()}
    elif isinstance(data, torch.Tensor):
        return data.clone()
    else:
        return data


def _run_single_test(test: TestCase):
    """
    Runs a single test case. Do not call directly
    """
    from submission import custom_kernel
    data = generate_input(**test.args)
    torch.cuda.synchronize()
    submission_output = custom_kernel(_clone_data(data))
    torch.cuda.synchronize()
    return check_implementation(data, submission_output)

def run_single_test(pool: multiprocessing.Pool, test: TestCase):
    """
    Runs a single test in another process with timeout.
    """
    try:
        result = pool.apply_async(_run_single_test, (test,))
        return result.get(timeout=30)  # 30 second timeout
    except multiprocessing.TimeoutError:
        # Process hung, terminate it
        pool.terminate()
        pool.join()
        return False, "Test timed out after 30 seconds"
    except Exception as e:
        return False, f"Test failed with exception: {str(e)}"


def run_testing(logger: PopcornOutput, pool: multiprocessing.Pool, tests: list[TestCase]):
    """
    Executes the actual test case code and checks for correctness.

    @param logger: A PopcornOutput object used for logging test results.
    @param tests: A list of TestCase objects representing the test cases to be executed.
    @return: An integer representing the exit status: 0 if all tests pass, otherwise 112.
    """
    passed = True
    logger.log("test-count", len(tests))
    for idx, test in enumerate(tests):
        logger.log(f"test.{idx}.spec", test.spec)
        good, message = run_single_test(pool, test)
        if not good:
            logger.log(f"test.{idx}.status", "fail")
            logger.log(f"test.{idx}.error", message)
            passed = False
        else:
            logger.log(f"test.{idx}.status", "pass")
            if message:
                logger.log(f"test.{idx}.message", message)

    clean_up_ninja_files()
    if passed:
        logger.log("check", "pass")
        return 0
    else:
        logger.log("check", "fail")
        return 112


def _run_single_benchmark(test: TestCase, recheck: bool, max_repeats: int, max_time_ns: float) -> Stats | Any:
    """
    Runs one benchmark. Do not call directly.
    """
    from submission import custom_kernel

    durations = []
    # generate input data once
    data = generate_input(**test.args)
    check_copy = _clone_data(data)
    #  first, one obligatory correctness check
    output = custom_kernel(data)
    good, message = check_implementation(check_copy, output)
    if not good:
        return message

    # now, do multiple timing runs without further correctness testing
    # there is an upper bound of 100 runs, and a lower bound of 3 runs;
    # otherwise, we repeat until we either measure at least 10 full seconds,
    # or the relative error of the mean is below 1%.

    bm_start_time = time.perf_counter_ns()
    for i in range(max_repeats):
        if recheck:
            # Force Python Garbage Collection
            gc.collect()
            # Force PyTorch to release cached memory back to OS/allocator
            torch.cuda.empty_cache()

            # ensure we use a different seed for every benchmark
            if "seed" in test.args:
                test.args["seed"] += 13

            data = generate_input(**test.args)
            check_copy = _clone_data(data)
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        clear_l2_cache()

        start_event.record()
        output = custom_kernel(data)
        end_event.record()
        torch.cuda.synchronize()
        # duration = start_event.elapsed_time(end_event) * 1e6  # Convert ms to ns
        duration = start_event.elapsed_time(end_event)

        if recheck:
            good, message = check_implementation(check_copy, output)
            if not good:
                return message

        del output
        durations.append(duration)

        if i > 1:
            total_bm_duration = time.perf_counter_ns() - bm_start_time
            stats = calculate_stats(durations)
            # stop if either
            # a) relative error dips below 0.1%
            # b) we exceed the total time limit for benchmarking the kernel
            # c) we exceed 2 minutes of total wallclock time.
            if stats.err / stats.mean < 0.001 or stats.mean * stats.runs > max_time_ns or total_bm_duration > 120e9:
                break

    return calculate_stats(durations)


def run_single_benchmark(pool: multiprocessing.Pool, test: TestCase, recheck: bool, max_repeats: int,
                         max_time_ns: float):
    """
    For a particular test case, check correctness (if applicable) and grab runtime results.

    @param pool: Process on which the benchmark will be launched.
    @param test: TestCase object.
    @param recheck: Flag for whether to explicitly check functional correctness.
    @param max_repeats: Number of trials to repeat.
    @param max_time_ns: Timeout time in nanoseconds.
    @return: A Stats object for this particular benchmark case or an error if the test fails.
    """
    return pool.apply(_run_single_benchmark, (test, recheck, max_repeats, max_time_ns))


def run_benchmarking(logger: PopcornOutput, pool: multiprocessing.Pool, tests: list[TestCase]):
    """
    Executes benchmarking code for a CUDA Kernel and logs runtimes.

    @param logger: A PopcornOutput object used for logging benchmark results.
    @param pool: Process on which the benchmarks will be launched.
    @param tests: A list of TestCase objects representing the test cases to be benchmarked.
    @return: An integer representing the exit status: 0 if all benchmarks pass, otherwise 112.
    """
    def fmt(x):
        if isinstance(x, float):
            return f"{x:,.3f}"      # comma + 3 decimals
        return f"{x:,}"             # integers get commas only

    # warm up
    run_single_benchmark(pool, tests[0], False, 100, 10e7)

    passed = True
    logger.log("benchmark-count", len(tests))
    for idx, test in enumerate(tests):
        logger.log(f"benchmark.{idx}.spec", test.spec)
        result = run_single_benchmark(pool, test, False, 100, 10e9)

        if isinstance(result, Stats):
            lines = []
            for field in dataclasses.fields(Stats):
                val = getattr(result, field.name)
                if field.name == "runs":
                    lines.append(f"{field.name}={fmt(val)}")
                else:
                    lines.append(f"{field.name}={fmt(val)} ms")
            logger.log(f"benchmark.{idx}", ", ".join(lines))

        # if isinstance(result, Stats):
        #     for field in dataclasses.fields(Stats):
        #         logger.log(f"benchmark.{idx}.{field.name}", getattr(result, field.name))
        else:
            passed = False
            logger.log(f"benchmark.{idx}.status", "fail")
            logger.log(f"benchmark.{idx}.error", result)

    clean_up_ninja_files()
    if passed:
        logger.log("check", "pass")
        return 0
    else:
        logger.log("check", "fail")
        return 112

def parse_ncu_report(file_path):
    import ncu_report
    my_context = ncu_report.load_report(file_path)
    
    # Define metrics with their nicknames and types
    metrics = {
        'gpu__time_duration.sum': {
            'nickname': 'Duration',
            'type': 'Counter',
            'unit': 'ns'
        },
        'sm__throughput.avg.pct_of_peak_sustained_elapsed': {
            'nickname': 'Compute_Throughput',
            'type': 'Throughput',
            'unit': '%'
        },
        'sm__instruction_throughput.avg.pct_of_peak_sustained_active': {
            'nickname': 'SM_Busy',
            'type': 'Throughput',
            'unit': '%'
        },
        'l1tex__throughput.avg.pct_of_peak_sustained_elapsed': {
            'nickname': 'L1_Cache_Throughput',
            'type': 'Throughput',
            'unit': '%'
        },
        'lts__throughput.avg.pct_of_peak_sustained_elapsed': {
            'nickname': 'L2_Cache_Throughput',
            'type': 'Throughput',
            'unit': '%'
        },
        'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed': {
            'nickname': 'DRAM_Throughput',
            'type': 'Throughput',
            'unit': '%'
        },
        'l1tex__t_sector_hit_rate.pct': {
            'nickname': 'L1_Cache_Hit_Rate',
            'type': 'Ratio',
            'unit': '%'
        },
        'lts__t_sector_hit_rate.pct': {
            'nickname': 'L2_Cache_Hit_Rate',
            'type': 'Ratio',
            'unit': '%'
        },
        'dram__bytes_read.sum': {
            'nickname': 'DRAM_Read',
            'type': 'Counter',
            'unit': 'bytes'
        },
        'dram__bytes_write.sum': {
            'nickname': 'DRAM_Write',
            'type': 'Counter',
            'unit': 'bytes'
        },
        'l1tex__m_xbar2l1tex_read_bytes.sum': {
            'nickname': 'L2_to_L1_Traffic',
            'type': 'Counter',
            'unit': 'bytes'
        },
        'l1tex__m_l1tex2xbar_write_bytes.sum': {
            'nickname': 'L1_to_L2_Traffic',
            'type': 'Counter',
            'unit': 'bytes'
        },
        'sm__sass_l1tex_m_xbar2l1tex_read_bytes_mem_global_op_ldgsts_cache_bypass.sum': {
            'nickname': 'L2_to_SHMEM_Traffic',
            'type': 'Counter',
            'unit': 'bytes'
        }
    }
    
    def format_value(value, metric_info):
        """Format value based on metric type and unit"""
        if value is None:
            return "N/A"
        
        metric_type = metric_info['type']
        unit = metric_info['unit']
        
        if metric_type == 'Counter':
            if unit == 'ns':
                # Format time duration
                if value >= 1_000_000:  # >= 1ms
                    return f"{value / 1_000_000:.2f} ms"
                elif value >= 1_000:  # >= 1us
                    return f"{value / 1_000:.2f} us"
                else:
                    return f"{value:.2f} ns"
            elif unit == 'bytes':
                # Format bytes
                if value >= 1_073_741_824:  # >= 1GB
                    return f"{value / 1_073_741_824:.2f} GB"
                elif value >= 1_048_576:  # >= 1MB
                    return f"{value / 1_048_576:.2f} MB"
                elif value >= 1_024:  # >= 1KB
                    return f"{value / 1_024:.2f} KB"
                else:
                    return f"{value:.2f} B"
        elif metric_type in ['Throughput', 'Ratio']:
            if unit == '%':
                return f"{value:.2f}%"
        
        # Default formatting
        return f"{value:.2f}"
    
    # Get the first range (usually there's only one)
    my_range = my_context.range_by_idx(0)
    
    # Find the longest nickname for alignment
    max_nickname_len = max(len(info['nickname']) for info in metrics.values())
    
    # Process each kernel
    report = "NCU Report:"
    for j in range(my_range.num_actions()):
        my_action = my_range.action_by_idx(j)
        kernel_name = my_action.name()
        
        # Extract metrics and build string
        metric_strings = []
        for metric_name, metric_info in metrics.items():
            metric_obj = my_action.metric_by_name(metric_name)
            value = metric_obj.as_double() if metric_obj is not None else None
            formatted_value = format_value(value, metric_info)
            
            # Left-align nickname, right-align value
            nickname = metric_info['nickname'].ljust(max_nickname_len)
            metric_strings.append(f"  {nickname} : {formatted_value}")
        
        # Concatenate as string
        result = "\n".join(metric_strings)
        report += f"\n\nKernel {j}: {kernel_name}\n"
        report += result
    
    return report

def run_profiling(logger: PopcornOutput, tests: list[TestCase]):
    """
    Profile a single test case with Nsight Compute (ncu).
    Produces a .ncu-rep and returns a text summary (CSV or text) extracted via ncu --import.
    """
    test = tests[-1]
    # logger.log("benchmark-count", len(tests))

    import json, subprocess, tempfile, shlex

    # Allow overrides via env
    NCU = os.getenv("NCU_PATH", "ncu")
    NCU_SET = os.getenv("NCU_SET", "full")  # or "full" if you want everything

    # Build a tiny one-shot Python that runs the kernel once
    # (keeps your current generate_input/custom_kernel semantics)
    
    one_shot = (
        "import torch; "
        "from reference import generate_input; "
        "from submission import custom_kernel; "
    )
    payload = {
        "args": test.args
    }
    one_shot += (
        f"args={json.dumps(payload['args'])}; "
        "data=generate_input(**args); "
        "torch.cuda.synchronize(); "
        "custom_kernel(data); "
        "torch.cuda.synchronize(); "
    )

    profile_data_folder = "profile_data"
    if not os.path.exists(profile_data_folder):
        os.makedirs(profile_data_folder)

    export_prefix = os.path.join(profile_data_folder, "profile")

    # 1) Run the kernel under ncu to collect the report
    cmd = [
        NCU,
        "--target-processes", "all",
        "--set", NCU_SET,
        "--force-overwrite",
        "--export", export_prefix,
        sys.executable, "-c", one_shot
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        print("=== NCU FAILED ===", file=sys.stderr)
        print("STDOUT:", e.stdout, file=sys.stderr)
        print("STDERR:", e.stderr, file=sys.stderr)
        print("Return code:", e.returncode, file=sys.stderr)
        clean_up_ninja_files()
        raise

    # 2) Extract a readable report from the .ncu-rep
    rep_path = export_prefix + ".ncu-rep"
    report_text = parse_ncu_report(rep_path)
    # print(f"report_text: {report_text}")

    logger.log(f"benchmark.{0}.spec", tests[0].spec)
    logger.log(f"benchmark.{0}.report", report_text)
    logger.log("check", "pass")
    clean_up_ninja_files()
    return 0

def clean_up_ninja_files():
    files_to_remove=(
        ".ninja_log",
        ".ninja_deps",
        "build.ninja",
        "kernel_cuda.so",
        "cuda.cu",
        "cuda.cuda.o",
        "main.cpp",
        "main.o",
    )
    for file in files_to_remove:
        if os.path.exists(file):
            os.remove(file)


def main():
    if len(sys.argv) < 3:
        return 2

    mode = sys.argv[1]
    seed = os.getenv("POPCORN_SEED")
    os.unsetenv("POPCORN_SEED")
    seed = int(seed) if seed else None
    set_seed(seed or 42)
    tests = get_test_cases(sys.argv[2], seed)

    try:
        from submission import custom_kernel
    except Exception as e:
        print(f"Compilation failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

    with PopcornOutput(1) as logger:
        import multiprocessing
        mp_context = multiprocessing.get_context('spawn')
        with mp_context.Pool(1) as pool:
            if mode == "test":
                return run_testing(logger, pool, tests)
            if mode == "benchmark":
                return run_benchmarking(logger, pool, tests)
            elif mode == "profile":
                run_profiling(logger, tests)
            else:
                return 2


if __name__ == "__main__":
    sys.exit(main())
```

### `problems/utils.py`

```python
import os
import random
import numpy as np
import torch


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device(use_cuda: bool = True) -> torch.device:
    """Get the appropriate device (GPU or CPU)."""
    if use_cuda:
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            print("No compatible GPU found. Falling back to CPU.")
    return torch.device("cpu")


# Adapted from https://github.com/linkedin/Liger-Kernel/blob/main/test/utils.py
@torch.no_grad()
def verbose_allclose(
        received: torch.Tensor,
        expected: torch.Tensor,
        rtol=1e-05,
        atol=1e-08,
        max_print=5
) -> list[str]:
    """
    Assert that two tensors are element-wise equal within a tolerance, providing detailed information about mismatches.

    Parameters:
    received (torch.Tensor): Tensor we actually got.
    expected (torch.Tensor): Tensor we expected to receive.
    rtol (float): Relative tolerance; relative to expected
    atol (float): Absolute tolerance.
    max_print (int): Maximum number of mismatched elements to print.

    Raises:
    AssertionError: If the tensors are not all close within the given tolerance.
    """
    # Check if the shapes of the tensors match
    if received.shape != expected.shape:
        return ["SIZE MISMATCH"]

    # Calculate the difference between the tensors
    diff = torch.abs(received - expected)

    # Determine the tolerance
    tolerance = atol + rtol * torch.abs(expected)

    # Find tolerance mismatched elements
    tol_mismatched = diff > tolerance

    # Find nan mismatched elements
    nan_mismatched = torch.logical_xor(torch.isnan(received), torch.isnan(expected))

    # Find +inf mismatched elements
    posinf_mismatched = torch.logical_xor(torch.isposinf(received), torch.isposinf(expected))
    # Find -inf mismatched elements
    neginf_mismatched = torch.logical_xor(torch.isneginf(received), torch.isneginf(expected))

    # Find all mismatched elements
    mismatched = torch.logical_or(
        torch.logical_or(tol_mismatched, nan_mismatched),
        torch.logical_or(posinf_mismatched, neginf_mismatched),
    )

    mismatched_indices = torch.nonzero(mismatched)

    # Count the number of mismatched elements
    num_mismatched = mismatched.count_nonzero().item()

    # Generate detailed information if there are mismatches
    if num_mismatched >= 1:
        mismatch_details = [f"Number of mismatched elements: {num_mismatched}"]

        for index in mismatched_indices[:max_print]:
            i = tuple(index.tolist())
            mismatch_details.append(f"ERROR AT {i}: {received[i]} {expected[i]}")
        if num_mismatched > max_print:
            mismatch_details.append(f"... and {num_mismatched - max_print} more mismatched elements.")
        return mismatch_details

    return []


@torch.no_grad()
def verbose_allequal(received: torch.Tensor, expected: torch.Tensor, max_print: int=5):
    """
    Assert that two tensors are element-wise perfectly equal, providing detailed information about mismatches.

    Parameters:
    received (torch.Tensor): Tensor we actually got.
    expected (torch.Tensor): Tensor we expected to receive.
    max_print (int): Maximum number of mismatched elements to print.

    Returns:
         Empty string if tensors are equal, otherwise detailed error information
    """
    mismatched = torch.not_equal(received, expected)
    mismatched_indices = torch.nonzero(mismatched)

    # Count the number of mismatched elements
    num_mismatched = mismatched.count_nonzero().item()

    # Generate detailed information if there are mismatches
    if num_mismatched >= 1:
        mismatch_details = [f"Number of mismatched elements: {num_mismatched}"]

        for index in mismatched_indices[:max_print]:
            i = tuple(index.tolist())
            mismatch_details.append(f"ERROR AT {i}: {received[i]} {expected[i]}")
        if num_mismatched > max_print:
            mismatch_details.append(f"... and {num_mismatched - max_print} more mismatched elements.")
        return mismatch_details

    return []


def match_reference(data, output, reference: callable, rtol=1e-05, atol=1e-08) -> tuple[bool, str]:
    """
    Convenient "default" implementation for tasks' `check_implementation` function.
    """
    expected = reference(data)
    reasons = verbose_allclose(output, expected, rtol=rtol, atol=atol)

    if len(reasons) > 0:
        return False, "mismatch found! custom implementation doesn't match reference: " + " ".join(reasons)

    return True, ''


def make_match_reference(reference: callable, **kwargs):
    def wrapped(data, output):
        return match_reference(data, output, reference=reference, **kwargs)
    return wrapped


class DeterministicContext:
    def __init__(self):
        self.allow_tf32 = None
        self.deterministic = None
        self.cublas = None

    def __enter__(self):
        self.cublas = os.environ.get('CUBLAS_WORKSPACE_CONFIG', '')
        self.allow_tf32 = torch.backends.cudnn.allow_tf32
        self.deterministic = torch.backends.cudnn.deterministic
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        torch.backends.cudnn.allow_tf32 = self.allow_tf32
        torch.backends.cudnn.deterministic = self.deterministic
        torch.use_deterministic_algorithms(False)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = self.cublas

def clear_l2_cache():
    # import cupy as cp
    # cp.cuda.runtime.deviceSetLimit(cp.cuda.runtime.cudaLimitPersistingL2CacheSize, 0)
    # create a large dummy tensor
    dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device="cuda")
    # write stuff to
    dummy.fill_(42)
    del dummy
```

---

## 题目 1：多通道直方图（Multi-channel Histogram）

> 题目路径：`problems/histogram/` ｜ 排行榜核心规格：`length = 1,048,576`，`num_channels = 512`，`num_bins = 256`

### 官方规范全文（`problems/histogram/README.md`）

高效的多通道直方图统计（multi-channel histogramming）是众多 GPU 工作负载中的基础原语。当大量线程与多个通道同时竞争更新相同的直方图桶（bin）时，朴素实现会遭受严重的**原子操作竞争（atomic contention）**与低效的**访存模式（memory access patterns）**。对该计算过程进行优化，能够集中检验并行度挖掘、共享内存（Shared Memory）私有化与线程同步等核心 GPU 编程概念。一个设计精良的直方图内核将成为高性能基础构建块，使图像处理、特征提取与数据预处理等下游任务直接受益。

#### 输入（Input）

- `num_bins`：直方图桶的数量。
- `array`：形状为 `[length, num_channels]` 的张量，包含取值范围在 `[0, num_bins - 1]` 内的整数值。

**测试用例参数**：

- `num_bins`：`256`
- `array` 形状：`[1048576, 512]`

#### 输出（Output）

- `histogram`：形状为 `[num_channels, num_bins]` 的张量，其中 `histogram[c][b]` 表示数值 `b` 在通道 `c` 中出现的次数。

**测试用例输出形状**：

- `histogram`：`[512, 256]`

简而言之，内核需为输入张量的每一个通道生成一份离散直方图，汇总该通道中所有元素的取值分布。

---

### 测试规格与官方源码走读（`problems/histogram/`）

#### `test_cases/test.txt`

```text
length: 1048576; num_channels: 512; num_bins: 256; seed: 1001
```

> **性能工程要点**：输入张量 `array` 的数据类型为 `torch.uint8`（总数据量 `1,048,576 × 512 × 1 B = 512 MB`），行主序连续存储（即同一行中相邻通道 `c` 在内存中连续）。若像参考实现那样按列切片做 512 次 `torch.bincount`，不仅存在 512 次核函数启动开销，还会引发严重的跨步非合并访存（strided uncoalesced access）。针对 H100 的 3.35 TB/s HBM3 带宽，理想实现应按行方向以宽向量（如 `uint4` / 128-bit 每次读取 16 个相邻通道）合并读入，并在共享内存中为通道维护私有桶（或分拆多副本以规避 Shared Memory Bank Conflict 与热点原子竞争），最后再归约写回全局显存。

#### `problems/histogram/reference.py`

```python
from utils import make_match_reference
import torch
from task import input_t, output_t

def ref_kernel(data: input_t) -> output_t:
    """
    Args:
        data:
            Tuple of (array, num_bins) where:
                array:    Tensor of shape [length, num_channels], containing integer
                          values in the range [0, num_bins - 1]
                num_bins: Number of histogram bins (defines allowed value range)
        output_dtype: Data type for the output histogram tensor (default: torch.int32)

    Returns:
        histogram:
            Tensor of shape [num_channels, num_bins], where histogram[c][b]
            contains the count of how many times value b appears in channel c.
    """

    array, num_bins = data

    output_dtype = torch.int32

    length, num_channels = array.shape
    histogram = torch.zeros(num_channels, num_bins, dtype=output_dtype, device=array.device)
    
    # Compute histogram for each channel
    for c in range(num_channels):
        channel_data = array[:, c]
        hist = torch.bincount(channel_data, minlength=num_bins)
        histogram[c] = hist[:num_bins]
    
    return histogram

def generate_input(length: int, num_channels: int, num_bins: int, seed: int) -> input_t:
    """
    Generates random input array with specified dimensions and value range.

    Args:
        length:       Number of elements in the first dimension
        num_channels: Number of channels in the second dimension
        num_bins:     Maximum value range (values will be in [0, num_bins-1])
        seed:         Random seed for reproducibility

    Returns:
        Tuple of (array, num_bins) where:
            array:    Tensor of shape [length, num_channels] with integer values in [0, num_bins-1]
            num_bins: The number of bins (same as input parameter)
    """

    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    input_dtype = torch.uint8

    # Generate random integers in range [0, num_bins-1]
    array = torch.randint(
        low=0,
        high=num_bins,
        size=(length, num_channels),
        generator=gen,
        device="cuda",
        dtype=input_dtype
    ).contiguous()

    return (array, num_bins)

check_implementation = make_match_reference(ref_kernel, rtol=1e-3, atol=1e-3)
```

#### `problems/histogram/templates/template.py`

```python
from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    """
    Args:
        data:
            Tuple of (array, num_bins) where:
                array:    Tensor of shape [length, num_channels], dtype=uint8, containing
                          integer values in the range [0, num_bins - 1]
                num_bins: Number of histogram bins (defines allowed value range)

    Returns:
        histogram:
            Tensor of shape [num_channels, num_bins], where histogram[c][b]
            contains the count of how many times value b appears in channel c.
    """
    array, num_bins = data
    pass
```

#### `problems/histogram/templates/template.cu`

> 注：本题 `wrap_cuda_submission.py` 绑定的 C++ 入口函数名为 `histogram_kernel(torch::Tensor data, int num_bins)`。

```cpp
#include <cuda_runtime.h>

//
// craete your function: __global__ void kernel(...) here
// Note: input data is of type uint8_t
//


// Host function to launch kernel
torch::Tensor histogram_kernel(
    torch::Tensor data,  // [length, num_channels], dtype=uint8
    int num_bins
) {
    TORCH_CHECK(data.device().is_cuda(), "Tensor data must be a CUDA tensor");

    const int length = data.size(0);
    const int num_channels = data.size(1);
    
    // Allocate output tensor
    auto options = torch::TensorOptions()
        .dtype(torch::kInt32)
        .device(data.device());
    torch::Tensor histogram = torch::zeros({num_channels, num_bins}, options);
    

    ////
    // Launch your kernel here


    ////


    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    return histogram;
}
```

---

## 题目 2：1D Occupancy Decoder 交叉注意力解码器（1D Occupancy Decoder Cross-Attention）

> 题目路径：`problems/1d-occupancy-decoder/` ｜ 模型定义位于 `model.py`

### 官方规范全文（`problems/1d-occupancy-decoder/README.md`）

模型定义位于 `model.py`。

#### 1. 为什么这个问题重要（Why This Problem Matters）

- **真实生产背景**：本解码器直接复刻了 [Roblox 开源的三维网格生成模型 Cube3D](https://github.com/Roblox/cube) 中的核心模块与输入规模——在该模型中，密集的三维查询点网格需要从紧凑的潜变量编码（latent codes）中重建出空间占据场（occupancy fields）。
- **前向传播流水线结构**：整个流水线依次将原始三维查询坐标做嵌入映射，与潜变量特征执行交叉注意力（Cross-Attention），经过归一化，最终输出占据概率的对数几率（occupancy logits）。
- **极端不对称的序列长度**：查询序列规模（`250,000 × 768`）远远大于潜变量键/值序列规模（`1,024 × 768`）。相比之下，标准 FlashAttention 基准测试通常面对的是长度大致均衡或仅适度倾斜的序列（例如 `2k × 2k` 或 `4k × 1k`）。

#### 2. 张量形状流转与调用图（Shape Accounting and Call Graph）

- **Queries**：`[B, 250k, 3]` → `MLPEmbedder` → `[B, 250k, 768]`
- **Latents**：`[B, 1024, 768]`
- **Cross-attention**：`queries × latents → [B, 250k, 768]`
- **LayerNorm + output projection**：`[B, 250k, 768] → [B, 250k, 1]`

#### 2.1 接口规范（Interface Specification）

你的实现必须严格匹配以下输入输出接口：

**输入类型（`input_t`）**：

```python
input_t = Tuple[torch.Tensor, torch.Tensor, ModelWeights]
```

输入为一个三元组，包含：

1. `queries`：形状为 `[batch_size, num_queries, q_in_dim]` 的 `torch.Tensor`
   - 输入查询坐标（三维坐标场景下通常 `q_in_dim = 3`）
2. `latents`：形状为 `[batch_size, num_latents, width]` 的 `torch.Tensor`
   - 供查询向量进行注意力汇聚的潜变量特征向量
3. `weights`：包含模型全部权重与偏置的 `ModelWeights` 字典：
   - **MLPEmbedder（`query_in`）**：
     - `query_in_in_layer_weight`：`[width, q_in_dim]` — 第一层线性变换权重
     - `query_in_in_layer_bias`：`[width]` — 第一层线性变换偏置
     - `query_in_out_layer_weight`：`[width, width]` — 第二层线性变换权重
     - `query_in_out_layer_bias`：`[width]` — 第二层线性变换偏置
   - **CrossAttention（`attn`）**：
     - `attn_c_q_weight`：`[width, width]` — Query 投影权重
     - `attn_c_q_bias`：`[width]` — Query 投影偏置
     - `attn_c_k_weight`：`[width, width]` — Key 投影权重
     - `attn_c_k_bias`：`[width]` — Key 投影偏置
     - `attn_c_v_weight`：`[width, width]` — Value 投影权重
     - `attn_c_v_bias`：`[width]` — Value 投影偏置
     - `attn_c_proj_weight`：`[width, width]` — 输出投影权重
     - `attn_c_proj_bias`：`[width]` — 输出投影偏置
   - **Output Projection（`out_proj`）**：
     - `out_proj_weight`：`[out_features, width]` — 最终线性层权重（通常为 `[1, width]`）
     - `out_proj_bias`：`[out_features]` — 最终线性层偏置（通常为 `[1]`）

**输出类型（`output_t`）**：

```python
output_t = torch.Tensor  # Shape: [batch_size, num_queries, 1]
```

**函数签名**：

针对 Python / Triton 提交：

```python
def custom_kernel(data: input_t) -> output_t:
    """
    Your implementation of the OneDOccupancyDecoder forward pass.
    
    Args:
        data: Tuple of (queries, latents, weights)
        
    Returns:
        Output tensor of shape [batch_size, num_queries, 1]
    """
    queries, latents, weights = data
    # Your implementation here
    return output
```

针对 CUDA 提交（`.cu` 文件）：如果你提交 CUDA 代码，打包脚本 `wrap_submission.py`（注：实际仓库中的文件名为 `wrap_cuda_submission.py`）会自动解包 `weights` 字典，并将全部 14 个权重/偏置张量作为独立参数传入。你的 `custom_kernel` 函数签名必须为：

```cpp
torch::Tensor custom_kernel(
    torch::Tensor queries,
    torch::Tensor latents,
    torch::Tensor query_in_in_layer_weight,
    torch::Tensor query_in_in_layer_bias,
    torch::Tensor query_in_out_layer_weight,
    torch::Tensor query_in_out_layer_bias,
    torch::Tensor attn_c_q_weight,
    torch::Tensor attn_c_q_bias,
    torch::Tensor attn_c_k_weight,
    torch::Tensor attn_c_k_bias,
    torch::Tensor attn_c_v_weight,
    torch::Tensor attn_c_v_bias,
    torch::Tensor attn_c_proj_weight,
    torch::Tensor attn_c_proj_bias,
    torch::Tensor out_proj_weight,
    torch::Tensor out_proj_bias
);
```

> **关键精度要求（CRITICAL）**：
> - **所有张量（输入、权重、偏置以及中间计算）均使用 `float16`（半精度）**；
> - **唯一例外：注意力中的 Softmax 运算必须使用 `float32` 以保证数值稳定性**：
>   - 注意力分数（attention scores）在 `float16` 下计算，但在执行 Softmax 之前必须转换为 `float32`；
>   - 在 `float32` 下完成 Softmax 后，再将结果转换回 `float16`；
>   - 这一规则与 PyTorch 的 `scaled_dot_product_attention` 内部采用 `float32` 计算 Softmax 的行为保持一致；
> - 所有张量均驻留在 CUDA 设备上。

> **其他要求**：
> - 所有权重与偏置张量均通过输入参数传入——切勿自行初始化或创建新的模型权重；
> - `LayerNorm` 层设置了 `elementwise_affine=False`，因此不含可学习参数（仅做均值方差归一化，且参考实现 `model.py` 中 `LayerNorm.forward` 在 `float32` 下执行后再转回原精度）；
> - 你的实现必须与参考实现的输出在误差容限内一致，以通过正确性检查。

#### 3. 参考资料（Some References）

- FlashAttention 原论文：[https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
- FlashAttention-3 博客与实现概览：[https://tridao.me/blog/2024/flash3/](https://tridao.me/blog/2024/flash3/)
- Triton 官方入门教程：[https://triton-lang.org/main/getting-started/tutorials/index.html](https://triton-lang.org/main/getting-started/tutorials/index.html)

#### 4. 硬件架构背景（H100 Reference）

- NVIDIA H100 Tensor Core 与 Hopper 架构白皮书：[https://resources.nvidia.com/en-us-tensor-core/nvidia-hopper-architecture](https://resources.nvidia.com/en-us-tensor-core/nvidia-hopper-architecture)
- 即使 Triton 在语法层面上隐藏了许多底层硬件细节，深入理解 **Tensor Core** 与 **TMA（Tensor Memory Accelerator）** 依然能帮助你合理推演理想的数据布局、MMA（矩阵乘加）形状以及多级流水线（pipelining）机会。

#### 5. 助教基线与 Triton 尝试实测数据（CA's Baseline and Triton Attempts）

以下全部测量均在 H100 GPU 上执行，配置为 `batch_size = 1`、`250k` queries、`1024` latents、`12` heads、`width = 768`：

| 方案变体（Variant） | 耗时（ms） | 相对 PyTorch 基线加速比 |
| :--- | :--- | :--- |
| PyTorch MLPEmbedder + PyTorch CrossAttention | `7.399 ± 0.003` | `1.00×` |
| Triton MLPEmbedder + Triton CrossAttention（未融合） | `9.158 ± 0.005` | `0.81×`（慢 19%） |
| Triton MLPEmbedder + PyTorch CrossAttention | `7.277 ± 0.080` | `1.02×`（快 2%） |

注：上述助教手写的跨注意力 Triton 移植大约耗时 5–6 小时。

---

### 测试规格与官方源码走读（`problems/1d-occupancy-decoder/`）

#### `test_cases/test.txt`

```text
batch_size: 1; num_queries: 250000; num_latents: 1024; width: 768; num_heads: 12; q_in_dim: 3; seed: 5531
```

> **架构优化洞察**：观察 `model.py` 的完整数据流，你会发现中间激活张量 `[1, 250000, 768]`（FP16 占用 **384 MB**）在 `MLPEmbedder.in_layer → SiLU → MLPEmbedder.out_layer → c_q → CrossAttention → c_proj → LayerNorm → out_proj` 之间被反复写回并读出 HBM！此外，`query_in.out_layer` 与 `attn.c_q` 是两个连续的纯线性层（中间无非线性激活！），数学上可以将两层线性变换直接合并为单个线性投影；同理，尾部的 `c_proj`、`LayerNorm` 与 `out_proj`（输出维度仅为 `1`）具备极高的融合潜力，能将数次 384 MB 级别的 HBM 往返压缩殆尽。

#### `problems/1d-occupancy-decoder/model.py`

```python
"""
Simplified 1DOccupancyDecoder forward pass.
Credits: https://github.com/Roblox/cube/blob/96249b74d68df8753d2ca40f3bed48aa43fd670f/cube3d/model/autoencoder/one_d_autoencoder.py#L345

Dimensions:
- queries: [B, 250k, 3] -> [B, 250k, 768]
- latents: [B, 1024, 768]
- Output: [B, 250k, 1]
"""

import math
import torch
import torch.nn as nn


def init_linear(module, embed_dim: int):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=math.sqrt(1.0 / embed_dim))
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)


class MLPEmbedder(nn.Module):
    """MLP with SiLU activation for query embedding."""
    
    def __init__(self, in_dim: int, embed_dim: int, bias: bool = True):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, embed_dim, bias=bias)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.apply(lambda m: init_linear(m, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class LayerNorm(nn.LayerNorm):
    def forward(self, input: torch.Tensor):
        y = super().forward(input.float())
        return y.type_as(input)


class CrossAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        q_dim=None,
        kv_dim=None,
        bias: bool = True,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0

        q_dim = q_dim or embed_dim
        kv_dim = kv_dim or embed_dim

        self.c_q = nn.Linear(q_dim, embed_dim, bias=bias)
        self.c_k = nn.Linear(kv_dim, embed_dim, bias=bias)
        self.c_v = nn.Linear(kv_dim, embed_dim, bias=bias)
        self.c_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.num_heads = num_heads

    def forward(self, x, c, attn_mask=None, is_causal: bool = False):
        q, k = self.c_q(x), self.c_k(c)
        v = self.c_v(c)

        b, l, d = q.shape
        s = k.shape[1]

        q = q.view(b, l, self.num_heads, -1).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(b, s, self.num_heads, -1).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(b, s, self.num_heads, -1).transpose(1, 2)  # (B, nh, T, hs)

        y = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=(attn_mask is not None) and is_causal,
        )

        y = y.transpose(1, 2).contiguous().view(b, l, d)
        y = self.c_proj(y)
        return y


class OneDOccupancyDecoder(nn.Module):
    """
    Simplified 1DOccupancyDecoder forward pass.
    - 250k queries attending to 1k KV tokens
    - MLP with SiLU activation for query projection
    - Cross-attention with LayerNorm
    - Output projection
    
    Args:
        q_in_dim: Input dimension for queries
        width: The width of the intermediate layers.
        num_heads: The number of attention heads for the cross-attention layer.
        out_features: Output dimension
        eps: Epsilon for layer normalization
    """
    
    def __init__(
        self,
        q_in_dim: int = 3,
        width: int = 768,
        num_heads: int = 12,
        out_features: int = 1,
        eps: float = 1e-6,
    ):
        super().__init__()
        
        self.query_in = MLPEmbedder(q_in_dim, width)
        self.attn = CrossAttention(
            embed_dim=width,
            num_heads=num_heads,
            bias=True,
        )
        self.ln = LayerNorm(width, elementwise_affine=False, eps=eps)
        self.out_proj = nn.Linear(width, out_features)

    def forward(self, queries: torch.Tensor, latents: torch.Tensor):
        """
        Forward pass.
        
        Args:
            queries: Input queries of shape [batch_size, num_queries, q_in_dim]
            latents: Input latents of shape [batch_size, num_latents, width]
            
        Returns:
            Output tensor of shape [batch_size, num_queries, out_features]
        """
        q = self.query_in(queries)
        x = self.attn(q, latents)
        x = self.out_proj(self.ln(x))
        return x
```

#### `problems/1d-occupancy-decoder/reference.py`

```python
import math
import torch
from task import input_t, output_t, ModelWeights
from model import OneDOccupancyDecoder


def ref_kernel(data: input_t) -> output_t:
    """
    Reference implementation of OneDOccupancyDecoder.
    
    Args:
        data: tuple of (queries, latents, weights) where:
            queries: input tensor of shape (batch_size, num_queries, q_in_dim)
            latents: input tensor of shape (batch_size, num_latents, width)
            weights: ModelWeights dictionary containing all model weights and biases
    Returns:
        Output tensor of shape (batch_size, num_queries, 1)
    """
    queries, latents, weights = data
    
    model = OneDOccupancyDecoder(
        q_in_dim=queries.shape[-1],
        width=latents.shape[-1],
        num_heads=12,
        out_features=1,
    ).to(queries.device, dtype=queries.dtype)
    
    # Load weights into the model
    model.query_in.in_layer.weight.data.copy_(weights['query_in_in_layer_weight'])
    model.query_in.in_layer.bias.data.copy_(weights['query_in_in_layer_bias'])
    model.query_in.out_layer.weight.data.copy_(weights['query_in_out_layer_weight'])
    model.query_in.out_layer.bias.data.copy_(weights['query_in_out_layer_bias'])
    
    model.attn.c_q.weight.data.copy_(weights['attn_c_q_weight'])
    model.attn.c_q.bias.data.copy_(weights['attn_c_q_bias'])
    model.attn.c_k.weight.data.copy_(weights['attn_c_k_weight'])
    model.attn.c_k.bias.data.copy_(weights['attn_c_k_bias'])
    model.attn.c_v.weight.data.copy_(weights['attn_c_v_weight'])
    model.attn.c_v.bias.data.copy_(weights['attn_c_v_bias'])
    model.attn.c_proj.weight.data.copy_(weights['attn_c_proj_weight'])
    model.attn.c_proj.bias.data.copy_(weights['attn_c_proj_bias'])
    
    model.out_proj.weight.data.copy_(weights['out_proj_weight'])
    model.out_proj.bias.data.copy_(weights['out_proj_bias'])
    
    model.eval()
    with torch.no_grad():
        output = model(queries, latents)
    
    return output


def generate_input(
    batch_size: int,
    num_queries: int,
    num_latents: int,
    width: int,
    num_heads: int,
    q_in_dim: int,
    seed: int,
) -> input_t:
    """
    Generates random input tensors for OneDOccupancyDecoder.

    Args:
        batch_size: Batch size
        num_queries: Number of query tokens
        num_latents: Number of latent tokens
        width: Embedding dimension
        q_in_dim: Query input dimension
        seed: Random seed
    Returns:
        Tuple of (queries, latents, weights) where weights is a ModelWeights dictionary
    """
    gen = torch.Generator(device='cuda')
    gen.manual_seed(seed)
    
    precision_dtype = torch.float16
    
    queries = torch.randn(
        batch_size, num_queries, q_in_dim,
        device='cuda', dtype=precision_dtype, generator=gen
    ).contiguous()
    
    latents = torch.randn(
        batch_size, num_latents, width,
        device='cuda', dtype=precision_dtype, generator=gen
    ).contiguous()
    
    # Create model to extract weights
    # Use a separate seed for model weights to ensure reproducibility
    # Set PyTorch's global generator for model initialization
    torch.manual_seed(seed + 1000)
    
    model = OneDOccupancyDecoder(
        q_in_dim=q_in_dim,
        width=width,
        num_heads=num_heads,
        out_features=1,
    ).to('cuda', dtype=precision_dtype)
    
    # Model initialization happens in __init__:
    # - MLPEmbedder uses init_linear (normal init for weights, zeros for bias)
    # - CrossAttention and out_proj use default PyTorch initialization (Kaiming uniform)
    # The seed ensures reproducibility
    # We convert to float16 to match the input dtype
    
    # Extract weights into dictionary
    weights: ModelWeights = {
        'query_in_in_layer_weight': model.query_in.in_layer.weight.data.clone().contiguous(),
        'query_in_in_layer_bias': model.query_in.in_layer.bias.data.clone().contiguous(),
        'query_in_out_layer_weight': model.query_in.out_layer.weight.data.clone().contiguous(),
        'query_in_out_layer_bias': model.query_in.out_layer.bias.data.clone().contiguous(),
        'attn_c_q_weight': model.attn.c_q.weight.data.clone().contiguous(),
        'attn_c_q_bias': model.attn.c_q.bias.data.clone().contiguous(),
        'attn_c_k_weight': model.attn.c_k.weight.data.clone().contiguous(),
        'attn_c_k_bias': model.attn.c_k.bias.data.clone().contiguous(),
        'attn_c_v_weight': model.attn.c_v.weight.data.clone().contiguous(),
        'attn_c_v_bias': model.attn.c_v.bias.data.clone().contiguous(),
        'attn_c_proj_weight': model.attn.c_proj.weight.data.clone().contiguous(),
        'attn_c_proj_bias': model.attn.c_proj.bias.data.clone().contiguous(),
        'out_proj_weight': model.out_proj.weight.data.clone().contiguous(),
        'out_proj_bias': model.out_proj.bias.data.clone().contiguous(),
    }
    
    return (queries, latents, weights)


def check_implementation(data: input_t, output: output_t) -> tuple[bool, str]:
    expected = ref_kernel(data)
    ok = torch.allclose(output, expected, rtol=1e-2, atol=1e-2)
    if not ok:
        return False, f"mismatch found! custom implementation doesn't match reference"
    return True, ""
```

#### `problems/1d-occupancy-decoder/task.py` 与 CUDA 包装机制示例

```python
from typing import TypedDict, TypeVar, Tuple
import torch

# Weights dictionary containing all model weights and biases
class ModelWeights(TypedDict):
    # MLPEmbedder (query_in)
    query_in_in_layer_weight: torch.Tensor  # [width, q_in_dim]
    query_in_in_layer_bias: torch.Tensor    # [width]
    query_in_out_layer_weight: torch.Tensor # [width, width]
    query_in_out_layer_bias: torch.Tensor   # [width]
    
    # CrossAttention (attn)
    attn_c_q_weight: torch.Tensor  # [width, width]
    attn_c_q_bias: torch.Tensor    # [width]
    attn_c_k_weight: torch.Tensor  # [width, width]
    attn_c_k_bias: torch.Tensor    # [width]
    attn_c_v_weight: torch.Tensor  # [width, width]
    attn_c_v_bias: torch.Tensor    # [width]
    attn_c_proj_weight: torch.Tensor # [width, width]
    attn_c_proj_bias: torch.Tensor   # [width]
    
    # Output projection
    out_proj_weight: torch.Tensor  # [out_features, width]
    out_proj_bias: torch.Tensor    # [out_features]

# Input type: (queries, latents, weights)
# queries: [batch_size, num_queries, q_in_dim]
# latents: [batch_size, num_latents, width]
# weights: ModelWeights dictionary containing all model weights and biases
input_t = Tuple[torch.Tensor, torch.Tensor, ModelWeights]
output_t = TypeVar("output_t", bound=torch.Tensor)

class TestSpec(TypedDict):
    batch_size: int
    num_queries: int
    num_latents: int
    width: int
    num_heads: int
    q_in_dim: int
    seed: int
```

以下是 `problems/1d-occupancy-decoder/templates/template.cu` 的官方启动模板（各题 `wrap_cuda_submission.py` 均采用 `torch.utils.cpp_extension.load_inline` 将 `submission.cu` 编译为独立 PyTorch 扩展模块并生成 `submission.py`，其余四题包装结构完全一致）：

```cpp
// Template for OneDOccupancyDecoder CUDA Kernel Submission
//
// This file shows the expected signature for your CUDA implementation.
// You must implement the kernel_body and custom_kernel functions below.

#include <torch/extension.h>
#include <cuda_runtime.h>

// TODO: Implement your CUDA kernel here
// Example kernel signature (you can modify as needed):
// Note: You'll need to pass all weight and bias tensors to your kernel
template <typename scalar_t>
__global__ void kernel_body(
    const scalar_t* __restrict__ queries,
    const scalar_t* __restrict__ latents,
    const scalar_t* __restrict__ query_in_in_layer_weight,
    const scalar_t* __restrict__ query_in_in_layer_bias,
    const scalar_t* __restrict__ query_in_out_layer_weight,
    const scalar_t* __restrict__ query_in_out_layer_bias,
    const scalar_t* __restrict__ attn_c_q_weight,
    const scalar_t* __restrict__ attn_c_q_bias,
    const scalar_t* __restrict__ attn_c_k_weight,
    const scalar_t* __restrict__ attn_c_k_bias,
    const scalar_t* __restrict__ attn_c_v_weight,
    const scalar_t* __restrict__ attn_c_v_bias,
    const scalar_t* __restrict__ attn_c_proj_weight,
    const scalar_t* __restrict__ attn_c_proj_bias,
    const scalar_t* __restrict__ out_proj_weight,
    const scalar_t* __restrict__ out_proj_bias,
    scalar_t* __restrict__ output,
    int64_t batch_size,
    int64_t num_queries,
    int64_t num_latents,
    int64_t q_in_dim,
    int64_t width
) {
    // TODO: Your CUDA kernel implementation
    // 
    // The forward pass should:
    // 1. Project queries through MLP with SiLU: [B, num_queries, q_in_dim] -> [B, num_queries, width]
    //    - Use query_in_in_layer_weight/bias and query_in_out_layer_weight/bias
    // 2. Cross-attention: [B, num_queries, width] attends to [B, num_latents, width]
    //    - Use attn_c_q/k/v/proj weights and biases
    // 3. LayerNorm + output projection: [B, num_queries, width] -> [B, num_queries, 1]
    //    - Use out_proj_weight/bias (LayerNorm has no learnable parameters)
}

// Required: Main function that will be called from Python
// Signature must match the updated input_t format with all weights
torch::Tensor custom_kernel(
    torch::Tensor queries,
    torch::Tensor latents,
    torch::Tensor query_in_in_layer_weight,
    torch::Tensor query_in_in_layer_bias,
    torch::Tensor query_in_out_layer_weight,
    torch::Tensor query_in_out_layer_bias,
    torch::Tensor attn_c_q_weight,
    torch::Tensor attn_c_q_bias,
    torch::Tensor attn_c_k_weight,
    torch::Tensor attn_c_k_bias,
    torch::Tensor attn_c_v_weight,
    torch::Tensor attn_c_v_bias,
    torch::Tensor attn_c_proj_weight,
    torch::Tensor attn_c_proj_bias,
    torch::Tensor out_proj_weight,
    torch::Tensor out_proj_bias
) {
    auto batch_size = queries.size(0);
    auto num_queries = queries.size(1);
    auto q_in_dim = queries.size(2);
    auto num_latents = latents.size(1);
    auto width = latents.size(2);
    
    auto output = torch::empty({batch_size, num_queries, 1}, queries.options());

    // TODO: Configure your kernel launch parameters
    int blocks = 1;
    int threads = 256;

    
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(queries.scalar_type(), "kernel_body", ([&] {
        kernel_body<scalar_t><<<blocks, threads>>>(
            queries.data_ptr<scalar_t>(),
            latents.data_ptr<scalar_t>(),
            query_in_in_layer_weight.data_ptr<scalar_t>(),
            query_in_in_layer_bias.data_ptr<scalar_t>(),
            query_in_out_layer_weight.data_ptr<scalar_t>(),
            query_in_out_layer_bias.data_ptr<scalar_t>(),
            attn_c_q_weight.data_ptr<scalar_t>(),
            attn_c_q_bias.data_ptr<scalar_t>(),
            attn_c_k_weight.data_ptr<scalar_t>(),
            attn_c_k_bias.data_ptr<scalar_t>(),
            attn_c_v_weight.data_ptr<scalar_t>(),
            attn_c_v_bias.data_ptr<scalar_t>(),
            attn_c_proj_weight.data_ptr<scalar_t>(),
            attn_c_proj_bias.data_ptr<scalar_t>(),
            out_proj_weight.data_ptr<scalar_t>(),
            out_proj_bias.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            batch_size,
            num_queries,
            num_latents,
            q_in_dim,
            width
        );
    }));

    //

    
    // Check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    // Synchronize to ensure kernel completion
    cudaDeviceSynchronize();
    
    return output;
}
```

---

## 题目 3：FlashAttention（Implementing FlashAttention）

> 题目路径：`problems/flashattention/` ｜ 排行榜基准配置：$(B, N, S, D) = (4, 64, 8192, 128)$，FP16

### 官方规范全文（`problems/flashattention/README.md`）

#### 1. 为什么这个问题重要（Why This Problem Matters）

标准自注意力（self-attention）随序列长度的扩展性极差，构成了现代大语言模型（LLMs）的核心性能瓶颈：

- **复杂度瓶颈（The Complexity Problem）**：标准注意力具有 $O(N^2)$ 的计算复杂度与显存空间复杂度。
- **内存墙瓶颈**（The Memory Wall Problem）：诸如 H100 这样的现代 GPU 拥有惊人的计算吞吐量，但片外显存带宽相对受限。标准注意力属于典型的**访存受限**（memory-bound）算子——它在高带宽显存（HBM，High Bandwidth Memory）与片上 SRAM 之间搬运数据所花费的时间，往往远超实际算术计算所耗费的时间。

FlashAttention 通过 **I/O 感知**（I/O-aware）设计直击上述痛点：它将数据尽可能驻留在高速片上 SRAM 中以大幅削减 HBM 读写次数，从而改善数据局部性、让计算单元保持饱和运转，并带来数倍的端到端性能跃升。

#### 2. FlashAttention 核心思想（High-Level Idea of FlashAttention）

FlashAttention 彻底避免了在 HBM 中物化（materializing）完整的注意力矩阵，而是完全在 GPU 有限的片上 SRAM 中逐块计算最终输出。

**三大核心概念**：

1. **分块（Tiling）**：从 HBM 中加载小块的 $Q$、$K$、$V$ 到片上 SRAM，在片上局部计算部分注意力结果。
2. **算子融合（Fusion）**：不再将完整的 $N \times N$ 注意力分数矩阵写回 HBM 再重新读出，而是将多步运算（矩阵乘、缩放、Softmax、加权聚合）直接融合进单个核函数内部执行。
3. **在线 Softmax（Online Softmax）**：维护动态统计量（逐行当前最大值与指数累加和），在逐块遍历 $K, V$ 的过程中增量式完成 Softmax 归一化，无需将整行注意力分数同时保存在内存中。

**推荐阅读**：

> **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** — *Tri Dao et al.*  
> [在 arXiv 阅读论文](https://arxiv.org/abs/2205.14135)
>
> [From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf)（华盛顿大学课程讲义，由 [FlashInfer](https://github.com/flashinfer-ai/flashinfer) 作者撰写）

#### 3. 输入输出与测试策略（Input/Output and Testing Strategy）

你需要使用 CUDA 内核或自选 DSL（并通过 PyTorch 扩展暴露接口）实现如下规格的函数。

**输入参数（均假定为 FP16 格式）**：

- `Q`（Query）：形状 $(B, N, S, D)$
- `K`（Key）：形状 $(B, N, S, D)$
- `V`（Value）：形状 $(B, N, S, D)$

其中：

- $B$：批大小（Batch size）
- $N$：注意力头数（Number of heads）
- $S$：序列长度（Sequence length）
- $D$：单头维度（Head dimension）

**输出**：

- `O`（Output）：形状 $(B, N, S, D)$，其数学定义为：

$$O = \text{softmax}\left(\frac{Q K^T}{\sqrt{D}}\right) V$$

**测试协议（Testing Protocol）**：

我们在 `test_cases/test.txt` 中提供了三种输入规模。建议在开发阶段先使用较小规模用例验证数值正确性；远程服务器在进行基准计时与性能剖析时仅运行最大规模配置（注意：最大配置在本地较小显存 GPU 上可能会触发显存不足 OOM 错误）。

#### 4. 性能参考（Performance Reference）

下表给出了官方性能参考数据；你也应随时查阅班级排行榜以了解同学们的最新极速方案（注：原表列头写作 $(B, N, H, D)$，其中第三维 $H$ 对应序列长度 $S$）：

| 配置 $(B, N, H, D)$ | 实现方式 | 延迟（ms） | 相对基线加速比 |
| :--- | :--- | :--- | :--- |
| **Small** $(1, 64, 1024, 128)$（RTX 5090） | PyTorch（Reference） | 0.61 | 1.0x |
| | **PyTorch（FlashAttention）** | **0.23** | **2.6x** |
| **Medium** $(2, 64, 4096, 128)$（RTX 5090） | PyTorch（Reference） | 24.7 | 1.0x |
| | **PyTorch（FlashAttention）** | **6.3** | **3.9x** |
| **Large** $(4, 64, 8192, 128)$（H100） | PyTorch（Reference） | 127 | 1.0x |
| | **PyTorch（FlashAttention）** | **28** | **4.5x** |

---

### 测试规格与官方源码走读（`problems/flashattention/`）

#### `test_cases/test.txt`

```text
batch_size: 1; num_heads: 64; seq_len: 1024; head_dim: 128; seed: 1118
batch_size: 2; num_heads: 64; seq_len: 4096; head_dim: 128; seed: 1118
batch_size: 4; num_heads: 64; seq_len: 8192; head_dim: 128; seed: 1118
```

> **代码走读要点**：
> - `reference.py` 以 `rtol=1e-2, atol=1e-2` 比对输出，并直接显式物化了形状高达 `(4, 64, 8192, 8192)` 的 FP16 分数矩阵（单矩阵即占 **32 GiB** 显存，这正是为何小显存机器会在 Large 用例上 OOM）。
> - `templates/template.cu` 提供了一个可运行的朴素单线程块（`dim3 threads(1)`）Online Softmax CUDA 骨架，甚至把中间输出累加器直接放在全局内存 `o_vec` 中——这是一个极佳的起点，但既无线程块内并行、无共享内存缓存，也未使用 Tensor Core（WMMA / WGMMA）与 TMA 异步预取。注意本题 `wrap_cuda_submission.py` 绑定的 C++ 入口函数名为 `flash_attention_forward`。
> - `templates/template_triton.py` 则直接搭建好了 Triton 网格划分与步幅（stride）传参骨架。

#### `problems/flashattention/reference.py`

```python
import math

import torch

from task import input_t, output_t
from utils import make_match_reference


def ref_kernel(data: input_t) -> output_t:
    """
    Reference implementation of Scaled Dot Product Attention.
    Attention(Q, K, V) = softmax(QK^T / sqrt(d)) V

    Args:
        data: tuple of (Q, K, V)
            Q: (batch_size, num_heads, seq_len, head_dim)
            K: (batch_size, num_heads, seq_len, head_dim)
            V: (batch_size, num_heads, seq_len, head_dim)
    Returns:
        Output tensor of shape (batch_size, num_heads, seq_len, head_dim)
    """
    q, k, v = data
    d_k = q.size(-1)

    # 1. Scores
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    # 2. Softmax
    attn_probs = torch.softmax(scores, dim=-1)

    # 3. Output
    output = torch.matmul(attn_probs, v)
    return output


def generate_input(
    batch_size: int, num_heads: int, head_dim: int, seq_len: int, seed: int
) -> input_t:

    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    dtype = torch.float16
    device = "cuda"

    q = torch.randn(
        batch_size,
        num_heads,
        seq_len,
        head_dim,
        device=device,
        dtype=dtype,
        generator=gen,
    )
    k = torch.randn(
        batch_size,
        num_heads,
        seq_len,
        head_dim,
        device=device,
        dtype=dtype,
        generator=gen,
    )
    v = torch.randn(
        batch_size,
        num_heads,
        seq_len,
        head_dim,
        device=device,
        dtype=dtype,
        generator=gen,
    )

    # Ensure contiguous for the CUDA kernel
    return (q.contiguous(), k.contiguous(), v.contiguous())


check_implementation = make_match_reference(ref_kernel, rtol=1e-2, atol=1e-2)
```

#### `problems/flashattention/templates/template_triton.py`

```python
import torch
import triton
import triton.language as tl
from task import input_t, output_t


@triton.jit
def flash_attention_kernel(
    # Pointers to matrices
    Q_ptr, K_ptr, V_ptr, O_ptr,
    # Matrix dimensions
    batch_size, num_heads, seq_len, head_dim,
    # Scaling factor
    scale,
    # Strides for tensor access
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_ob, stride_oh, stride_os, stride_od,
    # Block sizes
    BLOCK_SIZE_M: tl.constexpr,  # Number of queries per block
    BLOCK_SIZE_N: tl.constexpr,  # Number of keys/values per block
    BLOCK_SIZE_D: tl.constexpr,  # Head dimension block size
):
    """
    Triton implementation of FlashAttention with online softmax.

    This kernel processes attention in blocks to minimize HBM accesses,
    using online softmax to avoid materializing the full attention matrix.
    """
    # TODO: Your implementation goes here.
    pass

def flash_attention_forward(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Triton-based FlashAttention implementation.

    Args:
        Q: Query tensor of shape (batch_size, num_heads, seq_len, head_dim)
        K: Key tensor of shape (batch_size, num_heads, seq_len, head_dim)
        V: Value tensor of shape (batch_size, num_heads, seq_len, head_dim)

    Returns:
        Output tensor of shape (batch_size, num_heads, seq_len, head_dim)
    """
    # Ensure inputs are on CUDA and in FP16
    Q = Q.contiguous().cuda().half()
    K = K.contiguous().cuda().half()
    V = V.contiguous().cuda().half()

    # Extract dimensions
    batch_size, num_heads, seq_len, head_dim = Q.shape
    scale = 1.0 / (head_dim ** 0.5)

    # Create output tensor
    O = torch.empty_like(Q)

    # Define block sizes for tiling
    # These can be tuned for optimal performance
    BLOCK_SIZE_M = 64  # Number of queries per block (must be power of 2)
    BLOCK_SIZE_N = 64  # Number of keys/values per block (must be power of 2)
    BLOCK_SIZE_D = min(128, head_dim)  # Head dimension block size

    # Calculate grid dimensions
    grid = (
        batch_size,      # batch dimension
        num_heads,       # head dimension
        triton.cdiv(seq_len, BLOCK_SIZE_M),  # query sequence dimension
    )

    # Launch kernel
    flash_attention_kernel[grid](
        Q_ptr=Q, K_ptr=K, V_ptr=V, O_ptr=O,
        batch_size=batch_size, num_heads=num_heads,
        seq_len=seq_len, head_dim=head_dim,
        scale=scale,
        stride_qb=Q.stride(0), stride_qh=Q.stride(1),
        stride_qs=Q.stride(2), stride_qd=Q.stride(3),
        stride_kb=K.stride(0), stride_kh=K.stride(1),
        stride_ks=K.stride(2), stride_kd=K.stride(3),
        stride_vb=V.stride(0), stride_vh=V.stride(1),
        stride_vs=V.stride(2), stride_vd=V.stride(3),
        stride_ob=O.stride(0), stride_oh=O.stride(1),
        stride_os=O.stride(2), stride_od=O.stride(3),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_D=BLOCK_SIZE_D,
    )

    return O


def custom_kernel(data: input_t) -> output_t:
    """
    Wrapper function for FlashAttention using Triton implementation.

    Args:
        data: tuple of (Q, K, V) tensors
            Q: (batch_size, num_heads, seq_len, head_dim)
            K: (batch_size, num_heads, seq_len, head_dim)
            V: (batch_size, num_heads, seq_len, head_dim)

    Returns:
        Output tensor of shape (batch_size, num_heads, seq_len, head_dim)
    """
    q, k, v = data
    return flash_attention_forward(q, k, v)
```

#### `problems/flashattention/templates/template.cu`

```cpp
// flash_attention.cu
// Template for FlashAttention CUDA Kernel Submission

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <vector>

// Constants
#define TILE_SIZE 16

// ------------------------------------------------------------------------
// CUDA Kernel Implementation
// ------------------------------------------------------------------------

template <typename scalar_t>
__global__ void naive_flash_attention_kernel(
    const scalar_t* __restrict__ Q, const scalar_t* __restrict__ K,
    const scalar_t* __restrict__ V, scalar_t* __restrict__ O,
    const int batch_size, const int num_heads, const int seq_len,
    const int head_dim, const float scale) {
  // 1. Calculate Thread Indices
  // We map one block to one row of the Query (one token's attention)
  int bx = blockIdx.x;

  // Map linear block index to (Batch, Head, Token)
  int q_idx = bx;
  int token_idx = q_idx % seq_len;
  int head_idx = (q_idx / seq_len) % num_heads;
  int batch_idx = q_idx / (seq_len * num_heads);

  // 2. Calculate Global Memory Offsets
  // Standard layout: (Batch, Head, Seq, Dim)
  int base_offset = (batch_idx * num_heads * seq_len * head_dim) +
                    (head_idx * seq_len * head_dim);

  // Pointers to the specific row/vector for this thread
  const scalar_t* q_vec = Q + base_offset + (token_idx * head_dim);
  scalar_t* o_vec = O + base_offset + (token_idx * head_dim);

  // 3. Online Softmax State (Keep in float32 for numerical stability)
  float m_i = -INFINITY;  // Running max
  float l_i = 0.0f;       // Running sum of exponentials

  // Temporary Output Accumulator (in float32)
  // Since we can't dynamically allocate registers, we reuse the global output
  // buffer for storage, but we must be careful to read/write it as we go.
  // For this implementation, we simply assume we can overwrite O_vec.
  // Initialize Output to 0
  for (int d = 0; d < head_dim; ++d) {
    o_vec[d] = static_cast<scalar_t>(0.0f);
  }

  // 4. Iterate over Key/Value Blocks (Tiling)
  for (int j_block = 0; j_block < seq_len; j_block += TILE_SIZE) {
    // Handle edge case for last tile
    int valid_tile_size = min(TILE_SIZE, seq_len - j_block);

    // Process Tile
    for (int j = 0; j < valid_tile_size; ++j) {
      int k_idx = j_block + j;
      const scalar_t* k_vec = K + base_offset + (k_idx * head_dim);
      const scalar_t* v_vec = V + base_offset + (k_idx * head_dim);

      // A. Compute Dot Product: Q_i . K_j
      float score = 0.0f;
      for (int d = 0; d < head_dim; ++d) {
        // Cast to float for accumulation precision
        score += static_cast<float>(q_vec[d]) * static_cast<float>(k_vec[d]);
      }
      score *= scale;

      // B. Online Softmax Updates
      float m_prev = m_i;
      m_i = fmaxf(m_i, score);

      float alpha = expf(m_prev - m_i);
      float beta = expf(score - m_i);

      l_i = (l_i * alpha) + beta;

      // C. Update Output Accumulator
      // O_new = (O_old * alpha) + (V_j * beta)
      for (int d = 0; d < head_dim; ++d) {
        float o_val = static_cast<float>(o_vec[d]);
        float v_val = static_cast<float>(v_vec[d]);

        o_val = o_val * alpha + v_val * beta;

        o_vec[d] = static_cast<scalar_t>(o_val);
      }
    }
  }

  // 5. Final Normalization
  // O_final = O_acc / l_i
  for (int d = 0; d < head_dim; ++d) {
    float o_val = static_cast<float>(o_vec[d]);
    o_vec[d] = static_cast<scalar_t>(o_val / l_i);
  }
}

// ------------------------------------------------------------------------
// C++ / Python Interface
// ------------------------------------------------------------------------

// Required: Main function that will be called from Python
torch::Tensor flash_attention_forward(torch::Tensor Q, torch::Tensor K,
                                      torch::Tensor V) {
  // 1. Setup Output Tensor
  auto O = torch::empty_like(Q);

  // 2. Extract Dimensions
  const int batch_size = Q.size(0);
  const int num_heads = Q.size(1);
  const int seq_len = Q.size(2);
  const int head_dim = Q.size(3);
  const float scale = 1.0f / sqrtf(head_dim);

  // 3. Configure Kernel Launch Parameters
  // Grid: One block per query token (Total threads = B * H * L)
  // Block: 1 thread (This is a simplified naive kernel)
  int total_threads = batch_size * num_heads * seq_len;
  dim3 blocks(total_threads);
  dim3 threads(1);

  // 4. Dispatch and Launch
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      Q.scalar_type(), "naive_flash_attention_kernel", ([&] {
        naive_flash_attention_kernel<scalar_t><<<blocks, threads>>>(
            Q.data_ptr<scalar_t>(), K.data_ptr<scalar_t>(),
            V.data_ptr<scalar_t>(), O.data_ptr<scalar_t>(), batch_size,
            num_heads, seq_len, head_dim, scale);
      }));

  // 5. Check for kernel launch errors
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }

  // 6. Synchronize to ensure kernel completion
  // (Optional for standard PyTorch usage as generic stream syncs automatically,
  // but good for strict benchmarking boundaries)
  cudaDeviceSynchronize();

  return O;
}
```

---

## 题目 4：三维热传导方程 RK4 基准（3D Heat Equation – RK4 Benchmark）

> 题目路径：`problems/rk4/` ｜ 排行榜基准配置：`grid_size = 600`，`n_steps = 10`，FP32，容差 `rtol = 1e-6, atol = 1e-6`

### 官方规范全文（`problems/rk4/README.md`）

本题要求你复现并加速一个求解三维热传导方程的数值求解器，它将**高阶有限差分拉普拉斯算子（high-order finite-difference Laplacian）**与**经典四阶龙格-库塔（RK4）时间积分**相结合。你将从纯 PyTorch 实现的 `reference.py` 出发，我们也将以该参考实现为基准检验你所编写内核的正确性与性能。下文详细梳理了数学模型、数据布局与数值权衡，帮助你构建既高速又精确的 GPU 内核。

这是一道**科学计算基准题（scientific computing benchmark）**，能够让你深入历练高性能科学计算、访存模式优化以及显式时间步进格式（time-stepping schemes）。

#### 1. 物理与数学背景（Background）

我们在均匀三维笛卡尔网格上求解**三维热传导方程（3D heat equation）**：

$$\frac{\partial u}{\partial t} = \alpha \nabla^2 u$$

其中：

- $u = u(t, x, y, z)$ 表示温度（或任意标量物理场）；
- $\alpha$ 为常扩散系数（constant diffusion coefficient）；
- $\nabla^2 u = \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} + \frac{\partial^2 u}{\partial z^2}$ 为**拉普拉斯算子（Laplacian operator）**，度量某一点的温度与其邻域平均温度的偏离程度；
- 离散场尺寸为 $(N_x, N_y, N_z)$，三轴网格步长为 $(h_x, h_y, h_z)$（注：在 PyTorch 张量内存布局中，形状顺序为 `(Nz, Ny, Nx)`，即 `x` 轴位于最内层连续维度）。

初始场 $u_0$ 以 PyTorch 张量形式传入，求解器需将其向前推进 `n_steps` 个 RK4 时间步，步长 $\Delta t$ 由类 CFL 稳定性判据确定。

#### 2. 空间离散化（Spatial Discretization）

求解器采用**有限差分法**（finite difference method）近似拉普拉斯算子 $\nabla^2 u$。我们并非解析地求解偏导数，而是使用**模板**（stencil）近似各个方向的二阶偏导数——即按固定相对偏移访问周围邻近网格点，乘以对应权重系数后求和。

在本题中，我们采用**三维 8 阶精度（8th-order accurate）**模板来计算**二阶导数**。这意味着在每个坐标方向的正负两侧各访问 4 个邻点（加上中心点本身），总共构成一个 **25 点三维模板**（1 个中心点 + 4 个邻点 × 6 个方向 = 25 个点）。

![2 阶精度 3D 有限差分模板：7 点（中心点与 6 个方向各 1 个邻点）](/assets/images/asst5_rk4_1_o_3d_fd.png)

*上图（对照）：2 阶精度 3D 模板（7 点）。*

![8 阶精度 3D 有限差分模板：25 点（中心点与 ±x、±y、±z 六个方向各 4 个邻点）](/assets/images/asst5_rk4_4o_3d.png)

*上图（本题规范）：8 阶精度 3D 模板（25 点）。两图均源自 [ICA2016-0561.pdf](https://www.ness.music.ed.ac.uk/wp-content/uploads/2016/12/ICA2016-0561.pdf)。*

> **题目规格**：本内核实现用于计算**三维二阶偏导数**的 **8 阶精度**中心有限差分近似。

完整的拉普拉斯算子 $\nabla^2 u = \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} + \frac{\partial^2 u}{\partial z^2}$ 总共需要访问 **25 个网格点**（中心点，以及 $\pm x, \pm y, \pm z$ 六个方向上各 4 个邻点），如第二张示意图所示。

差分系数取自标准的半径为 4 的 8 阶中心有限差分公式（[Fornberg 1988, Table 1](https://doi.org/10.1090/S0025-5718-1988-0935077-0)）。记号 $C_n$ 表示距中心点偏移距离为 $n$ 的网格点所乘的系数：$C_0$ 对应中心点，$C_1$ 对应距离 $\pm 1$ 的邻点，$C_2$ 对应距离 $\pm 2$ 的邻点，依此类推：

| 系数（coefficient） | 精确数值（value） |
| :--- | :--- |
| $C_0$ | $-205 / 72$ |
| $C_1$ | $+8 / 5$ |
| $C_2$ | $-1 / 5$ |
| $C_3$ | $+8 / 315$ |
| $C_4$ | $-1 / 560$ |

> **边界处理说明（Boundary Handling）**：
>
> 在任意维度上距离边界不足 4 个单元的网格点（即任意维度索引满足 `< 4` 或 `>= N - 4` 的区域）在时间步进过程中**均不更新**。这些边界层被视为固定狄利克雷边界条件（fixed Dirichlet boundary conditions）——它们的值直接从输入复制并在整个推进过程中保持不变。

#### 3. 时间积分：经典四阶龙格-库塔法（Time Integration – Classical RK4）

为了将物理场从时刻 $t$ 推进到 $t + \Delta t$，我们需要对热传导方程进行时间积分。在通过有限差分完成空间离散化后，原偏微分方程转化为每个网格点上的常微分方程组：$\frac{du}{dt} = \alpha \nabla^2 u$。为了获得高精度数值解，我们采用**经典四阶段龙格-库塔方法（classical 4-stage Runge-Kutta method，简称 RK4）**，它在单个时间步内于四个不同的中间状态上评估拉普拉斯算子。

##### 理解 RK4（Understanding RK4）

RK4 是一种通过在每个时间步内对四个“阶段（stages）”采样斜率来高精度预估下一时刻解的常微分方程数值解法。

下图直观展示了 RK4 的工作机制。图中曲线代表真实解 $u(t)$ 随时间的演化。从最左端的当前点 $u_n$ 出发，RK4 在当前时间区间内的四个位置评估斜率（变化率）：

- **$k_1$**：区间**起点**处的斜率，通过在当前状态 $u_n$ 直接计算拉普拉斯算子获得（显式欧拉法仅使用这一项）；
- **$k_2$**：区间**中点**处的斜率，先利用 $k_1$ 向前试探半步得到中间状态，再在该状态上计算拉普拉斯算子；
- **$k_3$**：再次评估区间**中点**处的斜率，但这次改用 $k_2$（而非 $k_1$）向前推进半步得到更精确的中间状态，并在该处计算拉普拉斯算子；
- **$k_4$**：区间**终点**处的斜率，利用 $k_3$ 向前迈出完整一步到达终点状态，并在该终点处计算拉普拉斯算子。

值得注意的是，$k_2$ 与 $k_3$ 都在中点估计斜率，但 $k_3$ 依托修正后的斜率 $k_2$ 抵达中点，因而更加准确。通过综合起点、中点（两次递进估计）以及终点的斜率，并以权重 $(1, 2, 2, 1)$ 加权平均，RK4 取得了远高于仅用 $k_1$ 的欧拉法的数值精度。

![经典 RK4 四阶段斜率采样示意图（k1 至 k4）](/assets/images/asst5_rk4_Runge-Kutta_slopes.png)

*RK4 所使用的四个斜率估计 $k_1$ 至 $k_4$ 示意图，展示了它们在单个时间步内不同位置对解曲线的采样方式。图片来源：[HilberTraum](https://commons.wikimedia.org/wiki/User:HilberTraum)（CC BY-SA 4.0），转引自 [Wikipedia](https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods)。*

##### RK4 递推算法（The RK4 Algorithm）

在每一个时间步内，RK4 依次计算四个斜率估计并组合更新：

1. $k_1 = \alpha \, \nabla^2(u_n)$
2. $k_2 = \alpha \, \nabla^2\left(u_n + \frac{\Delta t}{2} k_1\right)$
3. $k_3 = \alpha \, \nabla^2\left(u_n + \frac{\Delta t}{2} k_2\right)$
4. $k_4 = \alpha \, \nabla^2\left(u_n + \Delta t \, k_3\right)$

随后使用加权平均更新至下一时刻的物理场：

$$u_{n+1} = u_n + \frac{\Delta t}{6}\left(k_1 + 2k_2 + 2k_3 + k_4\right)$$

权重 $(1, 2, 2, 1)$ 赋予了 RK4 **4 阶时间精度（4th-order accuracy）**——局部截断误差随时间步长按 $O(\Delta t^4)$ 缩放。

#### 4. 官方性能基线与精度要求（Performance Baselines）

参考实现（`reference.py`）使用 PyTorch 编写。你的 CUDA / Triton 内核应以显著超越下表基线为目标：

| 网格尺寸（Grid Size） | 时间步数（Time Steps） | PyTorch 基线（ms） | Naive Triton（ms） | Naive CUDA（ms） |
| :--- | :--- | :--- | :--- | :--- |
| 600 | 10 | 1458 ± 3 ms | 317 ± 3 ms | 148 ± 1 ms |

你可以通过定制内存访问模式、共享内存复用（例如 2.5D Z-axis 寄存器队列流式扫描 + XY 平面 Halo 分块）以及核函数融合（将每一阶段的拉普拉斯计算与 `u_stage` / 累加器更新融为一体，将每步 4 阶段原本庞大的中间张量显存读写降至最低）大幅超越 PyTorch 及朴素 CUDA/Triton 基线。

> **数值精度要求（Accuracy Requirement）**：评测框架要求最终物理场与参考实现达到约 `1e-6` 量级的一致性（`rtol = 1e-6`, `atol = 1e-6`），你的内核必须严格满足该精度约束（务必注意保持 FP32 累加，切勿随意开启会改变舍入精度的激进非标准近似）。

---

### 测试规格与官方源码走读（`problems/rk4/`）

#### `test_cases/test.txt`

```text
grid_size: 600; n_steps: 10; seed: 9231
```

> **代码走读要点**：
> - `600 × 600 × 600` 的单个 FP32 三维网格即占据 `216,000,000 × 4 B ≈ 864 MB` 显存！`reference.py` 在每一步 RK4 中反复对整个网格切片做加减乘并单独存储 `k1`、`k2`、`k3`、`k4`、`u_stage` 与 `f`，造成了高达数十 GB 的冗余 HBM 读写。
> - 仅用 **低存储 RK4 重构**（只维护当前场 `u`、工作阶段场 `u_stage` 与单份累加器 `u_acc`，将 4 个阶段分别与拉普拉斯计算融合），再结合 2.5D 切片（XY 块驻留 Shared Memory + Z 轴 9 点滑窗驻留寄存器），就能将 HBM 流量削减至接近物理理论下界。
> - 注意时间步长计算公式：$\Delta t = \frac{c}{\alpha (h_x^{-2} + h_y^{-2} + h_z^{-2})}$，其中常数 $c = 0.05$。

#### `problems/rk4/reference.py`

```python
from utils import make_match_reference, DeterministicContext
import torch
from task import input_t, output_t


def ref_kernel(data: input_t) -> output_t:
    """
    Reference implementation of 3D heat diffusion using a 9-point stencil
    and 4th-order Runge–Kutta (RK4) time integration using PyTorch.

    We solve:
        u_t = alpha * Laplacian(u)

    The Laplacian is computed with a 1D 9-point (radius-4) stencil
    in x, y, and z. We only update the interior points in each dim,
    leaving the boundary values unchanged.

    Args:
        data: Tuple of (u0, alpha, hx, hy, hz, n_steps)
            - u0:   initial field, shape (Nz, Ny, Nx)
            - alpha: diffusion coefficient
            - hx,hy,hz: grid spacings in x, y, z
            - n_steps: number of RK4 time steps
    Returns:
        Final field after n_steps RK4 updates of the 3D heat equation.
    """

    with DeterministicContext():
        u0, alpha, hx, hy, hz, n_steps = data

        # 3D 8th-order 2nd-derivative Laplacian coefficients
        c0 = -205.0 / 72.0
        c1 =   8.0  /  5.0
        c2 =  -1.0  /  5.0
        c3 =   8.0  / 315.0
        c4 =  -1.0  / 560.0

        # CFL stability (same constant, but now for RK4)
        c = 0.05

        # Current field
        u = u0.clone()
        device, dtype = u.device, u.dtype

        # Move scalars to same device/dtype as u
        alpha = torch.as_tensor(alpha, device=device, dtype=dtype)
        hx    = torch.as_tensor(hx,    device=device, dtype=dtype)
        hy    = torch.as_tensor(hy,    device=device, dtype=dtype)
        hz    = torch.as_tensor(hz,    device=device, dtype=dtype)

        inv_hx2 = 1.0 / (hx * hx)
        inv_hy2 = 1.0 / (hy * hy)
        inv_hz2 = 1.0 / (hz * hz)

        S  = inv_hx2 + inv_hy2 + inv_hz2
        dt = c / (alpha * S)

        # Radius of stencil
        r = 4

        # Interior slices (note that boundary values are not updated)
        zc = slice(r, -r)
        yc = slice(r, -r)
        xc = slice(r, -r)

        # Helper to compute Laplacian(u) on interior region 
        def laplacian_8th(u_field: torch.Tensor) -> torch.Tensor:
            uc = u_field[zc, yc, xc]

            # x-direction second derivative
            u_xx = (
                c0 * uc +
                c1 * (u_field[zc, yc, r+1:-r+1] + u_field[zc, yc, r-1:-r-1]) +
                c2 * (u_field[zc, yc, r+2:-r+2] + u_field[zc, yc, r-2:-r-2]) +
                c3 * (u_field[zc, yc, r+3:-r+3] + u_field[zc, yc, r-3:-r-3]) +
                c4 * (u_field[zc, yc, r+4:     ] + u_field[zc, yc, : -r-4])
            ) * inv_hx2

            # y-direction second derivative
            u_yy = (
                c0 * uc +
                c1 * (u_field[zc, r+1:-r+1, xc] + u_field[zc, r-1:-r-1, xc]) +
                c2 * (u_field[zc, r+2:-r+2, xc] + u_field[zc, r-2:-r-2, xc]) +
                c3 * (u_field[zc, r+3:-r+3, xc] + u_field[zc, r-3:-r-3, xc]) +
                c4 * (u_field[zc, r+4:     , xc] + u_field[zc, : -r-4,  xc])
            ) * inv_hy2

            # z-direction second derivative
            u_zz = (
                c0 * uc +
                c1 * (u_field[r+1:-r+1, yc, xc] + u_field[r-1:-r-1, yc, xc]) +
                c2 * (u_field[r+2:-r+2, yc, xc] + u_field[r-2:-r-2, yc, xc]) +
                c3 * (u_field[r+3:-r+3, yc, xc] + u_field[r-3:-r-3, yc, xc]) +
                c4 * (u_field[r+4:     , yc, xc] + u_field[: -r-4,  yc, xc])
            ) * inv_hz2

            return u_xx + u_yy + u_zz  

        # Workspace for next solution and intermediate stage field
        f        = torch.empty_like(u)   # u_{n+1} each step
        u_stage  = torch.empty_like(u)   # u_n + a*dt*k
        # Stage vectors (interior only)
        uc_shape = u[zc, yc, xc].shape
        k1 = torch.empty(uc_shape, device=device, dtype=dtype)
        k2 = torch.empty(uc_shape, device=device, dtype=dtype)
        k3 = torch.empty(uc_shape, device=device, dtype=dtype)
        k4 = torch.empty(uc_shape, device=device, dtype=dtype)

        for _ in range(n_steps):
            # Interior view of current u
            uc = u[zc, yc, xc]

            # ---- Stage 1: k1 = alpha * Lap(u_n), u_stage = u_n + dt/2 * k1 ----
            lap1 = laplacian_8th(u)
            k1.copy_(alpha * lap1)

            u_stage.copy_(u)  # start from u so boundaries are preserved
            u_stage[zc, yc, xc] = uc + 0.5 * dt * k1

            # ---- Stage 2: k2 = alpha * Lap(u_stage), u_stage = u_n + dt/2 * k2 ----
            lap2 = laplacian_8th(u_stage)
            k2.copy_(alpha * lap2)

            u_stage.copy_(u)  # reset from u again
            u_stage[zc, yc, xc] = uc + 0.5 * dt * k2

            # ---- Stage 3: k3 = alpha * Lap(u_stage), u_stage = u_n + dt * k3 ----
            lap3 = laplacian_8th(u_stage)
            k3.copy_(alpha * lap3)

            u_stage.copy_(u)
            u_stage[zc, yc, xc] = uc + dt * k3

            # ---- Stage 4: k4 = alpha * Lap(u_stage) ----
            lap4 = laplacian_8th(u_stage)
            k4.copy_(alpha * lap4)

            # ---- Final RK4 combination on interior ----
            f.copy_(u)  # boundaries unchanged
            f[zc, yc, xc] = uc + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            # Swap for next step
            u, f = f, u

        return u


def generate_input(grid_size: int, n_steps: int, seed: int) -> input_t:
    """
    Generates random 3D initial field input.
    Args:
        grid_size: 1 dimension of cubic grid input (Nx = Ny = Nz = grid_size)
        n_steps: number of RK4 time steps
        seed: for random number generator
    Returns:
        Tuple of (u0, alpha, hx, hy, hz, n_steps)
    """
    assert grid_size >= 9

    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    # Random diffusion coefficient alpha in [0.1, 5.0]
    alpha = torch.rand(1, generator=gen, device="cuda", dtype=torch.float32) * 4.9 + 0.1

    # Random grid spacings hx, hy, hz in [0.5, 2.0]
    hx = torch.rand(1, generator=gen, device="cuda", dtype=torch.float32) * 1.5 + 0.5
    hy = torch.rand(1, generator=gen, device="cuda", dtype=torch.float32) * 1.5 + 0.5
    hz = torch.rand(1, generator=gen, device="cuda", dtype=torch.float32) * 1.5 + 0.5

    # Generate input field: [grid_size, grid_size, grid_size]
    #Distribution: Standard normal (mean=0, std=1) via torch.randn()
    u0 = torch.randn(
        grid_size, grid_size, grid_size,
        device="cuda", dtype=torch.float32, generator=gen
    ).contiguous()

    return u0, alpha, hx, hy, hz, n_steps


check_implementation = make_match_reference(ref_kernel, rtol=1e-6, atol=1e-6)
```

#### `problems/rk4/templates/template.py`

```python
from task import input_t, output_t

def custom_kernel(data: input_t) -> output_t:
    """
    Args:
        data:
            Tuple of (u0, alpha, hx, hy, hz, n_steps) where:
                u0:      Tensor of shape (Nz, Ny, Nx), containing initial field values (float32)
                alpha:   Diffusion coefficient (float)
                hx:      Grid spacing in x direction (float)
                hy:      Grid spacing in y direction (float)
                hz:      Grid spacing in z direction (float)
                n_steps: Number of RK4 time steps (int)
    Returns:
        u:
            Tensor of shape (Nz, Ny, Nx), containing the field after n_steps RK4 updates
            of the 3D heat equation: u_t = alpha * Laplacian(u)
    """
    u0, alpha, hx, hy, hz, n_steps = data
    
    pass
```

#### `problems/rk4/templates/template.cu`

```cpp
#include <torch/extension.h>
#include <cuda_runtime.h>

// 
// Create your kernel functions here
// Example: __global__ void kernel(...) { ... }
// 

// Host function to launch kernel
torch::Tensor custom_kernel(
    torch::Tensor u0,
    float alpha,
    float hx,
    float hy,
    float hz,
    int n_steps
) {
    TORCH_CHECK(u0.device().is_cuda(), "Tensor u0 must be a CUDA tensor");
    TORCH_CHECK(u0.scalar_type() == torch::kFloat32, "u0 must be float32");
    TORCH_CHECK(u0.dim() == 3, "u0 must have shape (Nz, Ny, Nx)");

    const int Nz = u0.size(0);
    const int Ny = u0.size(1);
    const int Nx = u0.size(2);
    
    if (Nx < 9 || Ny < 9 || Nz < 9) {
        throw std::runtime_error("All dimensions must be >= 9 for radius-4 stencil.");
    }

    // Allocate output tensor (or reuse u0 for in-place)
    torch::Tensor result = u0.clone();  // TODO: Modify as needed
    


    ////
    // Launch your kernel here
    ////
    



    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    // Synchronize to ensure kernel completion
    cudaDeviceSynchronize();
    
    return result;
}
```

---

## 题目 5：SwiGLU 门控线性单元激活算子（SwiGLU）

> 题目路径：`problems/swiglu/` ｜ 排行榜基准配置：`batch_size = 256`，`seq = 64`，`in_features = 2048`，`hidden_size = 4096`，FP32

### 官方规范全文（`problems/swiglu/README.md`）

**SwiGLU**（Swish-Gated Linear Unit，Swish 门控线性单元）是现代大语言模型（LLMs）中广泛采用的激活函数，作为早期门控线性单元（GLU）的改进版本被提出。SwiGLU 广泛应用于众多主流大语言模型与现代 Transformer 架构的前馈网络层中。

其数学定义如下：

$$\text{SwiGLU}(x, W, V, b, c, \beta) = \text{Swish}(xW + b) \odot (xV + c)$$

其中 Swish 激活函数定义为：

$$\text{Swish}(x) = x \cdot \text{sigmoid}(\beta \cdot x)$$

```text
SwiGLU(x, W, V, b, c, beta) = Swish(xW + b) ⊙ (xV + c)
    where Swish(x) = x * sigmoid(beta * x)
```

#### 输入（Input）

- `x`：输入张量，形状为 `[batch_size, seq_len, in_features]`
- `W`：门控分支权重矩阵，形状为 `[in_features, hidden_size]`
- `V`：数值分支权重矩阵，形状为 `[in_features, hidden_size]`
- `b`：门控分支偏置向量，形状为 `[hidden_size,]`
- `c`：数值分支偏置向量，形状为 `[hidden_size,]`
- `beta`：Swish 激活函数的标量系数

#### 输出（Output）

- 输出张量，形状为 `[batch_size, seq_len, hidden_size]`

#### 参考文献（Reference）

- 原始参考论文：[Swish / SwiGLU 相关论文（arXiv:1710.05941v1）](https://arxiv.org/pdf/1710.05941v1)

---

### 测试规格与官方源码走读（`problems/swiglu/`）

#### `test_cases/test.txt`

```text
batch_size: 256; in_features: 2048; hidden_size: 4096; seed: 8846; seq: 64
```

> **代码走读与性能优化要点**：
> - 将输入展平为二维矩阵 $X$，尺寸高达 $M = 256 \times 64 = 16{,}384$，$K = 2048$，$N = 4096$（数据类型 `torch.float32`，精度容差 `rtol = 1e-2, atol = 1e-2`）。
> - 在 `reference.py` 中，`gate = x @ W + b`、`swish_gate = gate * torch.sigmoid(beta * gate)`、`value = x @ V + c` 与 `swish_gate * value` 之间产生了多个尺寸为 `[16384, 4096]`（单张量即 **256 MB**）的中间显存物化与两次独立读取 `x` 的 GEMM。通过**双权重共享输入分块融合（Dual-GEMM + Fused Epilogue）**，在同一个输出分块内一次性加载 `x` 的 tile，同步累加 `xW` 与 `xV`，并在寄存器内直接完成 `+ b`、`+ c`、`Swish` 与逐元素相乘，即可彻底消除中间大张量的 HBM 往返并复用输入矩阵 `x` 的显存带宽！
> - **模板避坑提示**：官方 `templates/template.cu` 第 36 行示例写的是 `auto output = torch::empty_like(x);`（其最后一维为 `in_features = 2048`），编写 CUDA 实现时务必修改为分配形状 `{x.size(0), x.size(1), W.size(1)}`（即 `[batch_size, seq_len, hidden_size]`）。

#### `problems/swiglu/reference.py`

```python
# from utils import verbose_allequal
import torch
from task import input_t, output_t


def ref_kernel(data: input_t) -> output_t:
    """
    Reference implementation of SwiGLU activation function.
    SwiGLU(x, W, V, b, c, beta) = Swish(xW + b) ⊙ (xV + c)
    where Swish(x) = x * sigmoid(beta * x)
    
    Args:
        data: tuple of (x, W, V, b, c, beta, seq) where:
            x: input tensor of shape (batch_size, seq_len, in_features)
            W: weight matrix of shape (in_features, hidden_size)
            V: weight matrix of shape (in_features, hidden_size)
            b: bias vector of shape (hidden_size,)
            c: bias vector of shape (hidden_size,)
            beta: scalar value for Swish activation
    Returns:
        Output tensor of shape (batch_size, seq_len, hidden_size)
    """
    x, W, V, b, c, beta = data
    
    # Compute xW + b
    gate = x @ W + b
    
    # Apply Swish activation: x * sigmoid(beta * x)
    swish_gate = gate * torch.sigmoid(beta * gate)
    
    # Compute xV + c
    value = x @ V + c
    
    # Element-wise multiplication
    return swish_gate * value


def generate_input(batch_size: int, in_features: int, hidden_size: int, seed: int, seq: int = None) -> input_t:
    """
    Generates random input tensors for SwiGLU.

    Args:
        batch_size: Batch size
        in_features: Input feature dimension
        hidden_size: Hidden dimension size
        seed: Random seed
        seq: Optional sequence length. If provided, generates 3D input (B, M, N)
    Returns:
        Tuple of (x, W, V, b, c, beta) tensors
    """
    gen = torch.Generator(device='cuda')
    gen.manual_seed(seed)
    
    precision_dtype = torch.float32

    # Always generate 3D input: (batch_size, seq_len, in_features)
    if seq is None:
        seq = 1  # Default to single token
    x = torch.randn(batch_size, seq, in_features, device='cuda', dtype=precision_dtype, generator=gen)
    
    W = torch.randn(in_features, hidden_size, device='cuda', dtype=precision_dtype, generator=gen)
    V = torch.randn(in_features, hidden_size, device='cuda', dtype=precision_dtype, generator=gen)
    
    W = torch.randn(in_features, hidden_size, device='cuda', dtype=precision_dtype, generator=gen)
    V = torch.randn(in_features, hidden_size, device='cuda', dtype=precision_dtype, generator=gen)
    
    b = torch.randn(hidden_size, device='cuda', dtype=precision_dtype, generator=gen)
    c = torch.randn(hidden_size, device='cuda', dtype=precision_dtype, generator=gen)
    
    beta = 1.0  # Standard beta value

    return (x.contiguous(), W.contiguous(), V.contiguous(), b.contiguous(), c.contiguous(), beta)


def check_implementation(data, output):
    expected = ref_kernel(data)
    ok = torch.allclose(output, expected, rtol=1e-2, atol=1e-2)
    if not ok:
        return False, "mismatch found! custom implementation doesn't match reference"
    return True, ""
```

#### `problems/swiglu/templates/template.py`

```python
from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    """
    Reference implementation of SwiGLU activation function.
    SwiGLU(x, W, V, b, c, beta) = Swish(xW + b) ⊙ (xV + c)
    where Swish(x) = x * sigmoid(beta * x)
    
    Args:
        data: tuple of (x, W, V, b, c, beta, seq) where:
            x: input tensor of shape (batch_size, seq_len, in_features)
            W: weight matrix of shape (in_features, hidden_size)
            V: weight matrix of shape (in_features, hidden_size)
            b: bias vector of shape (hidden_size,)
            c: bias vector of shape (hidden_size,)
            beta: scalar value for Swish activation
    Returns:
        Output tensor of shape (batch_size, seq_len, hidden_size)
    """
    x, W, V, b, c, beta = data
    pass
```

#### `problems/swiglu/templates/template.cu`

```cpp
// template.cu
// Template for SwiGLU CUDA Kernel Submission
//
// This file shows the expected signature for your CUDA implementation.
// You must implement the kernel_body and custom_kernel functions below.

#include <torch/extension.h>
#include <cuda_runtime.h>

// TODO: Implement your CUDA kernel here
// Example kernel signature (you can modify as needed):
template <typename scalar_t>
__global__ void kernel_body(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ W,
    const scalar_t* __restrict__ V,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ c,
    float beta,
    scalar_t* __restrict__ output
) {
    // TODO: Your CUDA kernel implementation
}

// Required: Main function that will be called from Python
// Signature must match: torch::Tensor custom_kernel(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, float)
torch::Tensor custom_kernel(
    torch::Tensor x,
    torch::Tensor W,
    torch::Tensor V,
    torch::Tensor b,
    torch::Tensor c,
    float beta
) {
    // TODO: Configure your kernel launch parameters
    auto output = torch::empty_like(x);
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "kernel_body", ([&] {
        kernel_body<scalar_t><<<blocks, threads>>>(
            x.data_ptr<scalar_t>(),
            W.data_ptr<scalar_t>(),
            V.data_ptr<scalar_t>(),
            b.data_ptr<scalar_t>(),
            c.data_ptr<scalar_t>(),
            beta,
            output.data_ptr<scalar_t>()
        );
    }));

    // Check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    // Synchronize to ensure kernel completion
    cudaDeviceSynchronize();

    return output;

}
```
