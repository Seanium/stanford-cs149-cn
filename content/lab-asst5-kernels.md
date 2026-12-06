本页完整翻译并整理 Stanford CS149 官方最终编程实验 **`asst5-kernels`（Assignment 5 - Write a Fast Kernel）** 的全部规范文档、评测与性能分析框架（`eval.py`、`utils.py`）以及五大前沿 GPU / AI 算子挑战题（**1D Occupancy Decoder**、**FlashAttention**、**Multi-channel Histogram**、**3D Heat Equation – RK4**、**SwiGLU**）的官方参考实现与启动代码模板。所有核心源码均逐字保留，供对照查阅与本地复现。

---

## 一、作业总览与评分标准（`README.md`）

**截止时间**：12 月 4 日（周四）23:59（**注意：本作业不可使用任何延期天数 / NO late days**）。  
**总分**：100 分（卓越表现可获最高 110 分加分）。

### 1.1 任务定位与目标

本次作业是一项开放式（open-ended）性能优化任务，与 CS149 之前的编程作业有所不同。请将其视为一个**精炼版课程期末项目**：项目工作量经过校准，投入约 2 个晚上的时间即可获得良好成绩；同时我们也保留了极高的深度空间，鼓励有志于深挖硬件极限的团队在**现代高端 GPU 上写出极速内核代码**。

本作业不设单一强制题目，也不以某个硬性绝对性能门槛作为得分标准。相反，我们提供了一组与 AI 和科学计算密切相关的候选内核（所有内核均附带 PyTorch 基线实现），要求你从中选择**一个（或多个）**内核，针对 **NVIDIA H100 GPU** 构建高性能优化实现。为了增加趣味性并帮助你了解自身方案在全班中的水平，课程为每个内核都维护了**班级排行榜（Class Leaderboard）**（链接见 Ed 帖子 `#870`）。

本作业的核心规则总结如下：

- **自选算子**：从下方提供的 5 个候选内核中任选一个或多个进行优化。
- **目标硬件**：代码将在课程组托管的 **H100 GPU** 上运行；若团队在 PA4 中仍有剩余 AWS 额度，也可选择在 AWS Trainium 上优化（但 Trainium 不设排行榜）。
- **编程工具链**：可直接编写原生 **CUDA**，或使用 [Triton](https://triton-lang.org/main/index.html)（`3.5.1`）或 [TileLang](https://tilelang.com/)（`0.1.6.post2`）等基于分块（tile-based）抽象的现代 AI 内核框架。
- **允许使用 LLM 辅助**：**允许以任意方式使用 [Stanford AI Playground](https://uit.stanford.edu/service/aiplayground) 中提供的任何大语言模型来辅助完成作业**——例如生成内核代码、解读 Profiler 报告并制定下一步优化策略等。
- **以工作日志为核心的评分方式**：成绩不取决于某个固定的性能数字（事实上我们期待部分团队——尤其是在 LLM 协助下——能够超越业界主流实现），而是由教学团队评估你提交的**工作日志（Work Log）**，考察你从基线出发逐步推进至最终最快版本的分析推理与工程决策过程。

总体而言，本次实验旨在训练真实工程场景下的开放式性能调优能力——即在没有现成“官方极速参考答案”可追赶的情况下，依靠数据测量与体系结构原理持续逼近硬件极限。

### 1.2 可选内核列表

- **Multi-channel Histogram**（`problems/histogram`）：多通道直方图统计
- **1D Occupancy Decoder Cross-Attention**（`problems/1d-occupancy-decoder`）：三维生成式模型（Roblox Cube3D）非对称交叉注意力解码器
- **FlashAttention**（`problems/flashattention`）：I/O 感知精确缩放点积注意力
- **3D Heat Equation – RK4 Benchmark**（`problems/rk4`）：三维热传导方程 8 阶 25 点模板与经典四阶龙格-库塔时间积分
- **SwiGLU**（`problems/swiglu`）：现代大语言模型核心门控线性单元激活算子

### 1.3 评分细则

本作业综合考察**投入深度（effort）**与**优化成效（success）**：

| 分数档位 | 评分标准 |
| :--- | :--- |
| **80 分** | 投入了较基础的工作量，但工作日志体现出运用课程概念完成了若干步性能优化，并取得了一定的加速比。 |
| **95 分** | 投入扎实，工作日志充分展示了运用课程体系结构与并行计算原理来解读运行时间与 Profiler 指标的能力，能够有理有据地论证测量结果为何指向下一步优化方案，系统性地探索了一组合理的优化路径；扎实的探索往往也会带来相当不错的最终性能数字。 |
| **95–110 分** | 在满足 95 分全部要求的基础上，进一步突破并取得了令人印象深刻的成果。达到 100 分通常对应在排行榜上取得优秀名次；超过 100 分的额外加分将视具体亮点逐案评定（Impress us, and you'll get rewarded!）。 |

> 注：尽管上述标准最低档为 80 分，但若教学团队认定提交内容未达到最低工作量要求，保留给出更低分数的权利。

---

## 二、环境配置、作业队列与 Profiling 使用指南

在本作业中，你无需自行租用云端 GPU 实例，而是在本地开发代码并通过命令行工具 **`popcorn-cli`** 提交至课程组托管的 H100 作业队列。作业完成后，系统将返回控制台日志、性能基准结果，以及（可选的）用于指导优化决策的性能分析报告（NCU Profile Report）。

### 第 1 步：安装 `popcorn-cli`

**方案 1：使用预编译二进制文件（推荐）**
1. 从本仓库的 `binary/` 目录下载对应平台的最新预编译包；
2. 解压归档文件；
3. 将二进制文件移动至系统 `PATH` 目录中。

**方案 2：从源码编译**（以下以 Myth 机器为例，本地机器流程相同）
1. 安装 Rust 工具链：
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```
2. 编译 CLI：
```bash
cd asst5-kernel && ./build.sh
```

### 第 2 步：配置服务器连接环境变量

请参阅 Ed 帖子 `#849` 中随 Assignment 5 发布的 `setup.sh` 脚本，运行以下命令完成环境变量配置：

```bash
bash setup.sh
```

### 第 3 步：注册并获取 Token（仅需运行一次）

为了向班级排行榜提交成绩，请使用你的 SUNet ID 和自定义队名（建议有趣且职场得体）完成注册：

```bash
popcorn-cli register --sunet-id <your_sunet_id> --nickname <your_unique_nickname_in_leaderboard>
```

注册后，Token、SUNet ID 与队名将保存在 `~/.popcorn.yaml` 中，用于后续所有提交的身份认证。

**重要提示**：
- 将 `<your_sunet_id>` 替换为真实 SUNet ID，将 `<your_nickname_in_leaderboard>` 替换为排行榜展示名称；
- 队名一经注册**不可更改**（若用相同 SUNet ID 重复注册，服务器会返回原有队名）。

### 第 4 步：开发你的内核方案

每个题目在 `problems/` 下拥有独立目录，内含 `templates/` 与 `test_cases/` 子目录，其中 `templates/template.py` 为 Python 提交模板，`templates/template.cu` 为 CUDA 提交模板。

#### 使用 Python / Triton / TileLang 编写
在对应题目目录下创建 `submission.py`，并遵循 `templates/template.py` 中定义的 `custom_kernel` 接口。远程 H100 作业队列环境预装 **`triton` (`3.5.1`)** 与 **`tilelang` (`0.1.6.post2`)**。

#### 使用原生 CUDA 编写
在对应题目目录下创建 `submission.cu`，遵循 `templates/template.cu` 的函数签名，通过 `wrap_cuda_submission.py` 生成 PyTorch 内联编译绑定。

**重要提示**：由于远程 H100 作业队列仅接受 `submission.py` 文件，在通过 `popcorn-cli` 提交或本地运行 `eval.py` 之前，必须先执行以下命令将 `submission.cu` 封装为 `submission.py`：

```bash
python wrap_cuda_submission.py <SUNet ID>
```

#### 本地 GPU 机器开发（可选）
若希望在本地 CUDA GPU（如 PA 剩余额度中的 AWS `g6.xlarge` / NVIDIA L4 GPU）上进行正确性验证与快速迭代（注意：最终性能调优与分析报告**必须针对 H100**，不同微架构的最优决策可能截然不同），可参考以下基于 `Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.8 (Ubuntu 24.04)` 的配置步骤：

```bash
source /opt/pytorch/bin/activate # 激活 PyTorch 环境
export PYTHONPATH="<path-to-asst5>/problems:$PYTHONPATH"
```

在对应题目目录（如 `problems/<fd/swiglu/histogram>`）中运行评测脚本：

```bash
python ../eval.py <test/benchmark/profile> test_cases/test.txt
```

`test.txt` 可按格式自定义测试张量形状；正式评测与基准测试仅使用指定的一组形状。

当使用 `profile` 模式时，`eval.py` 会调用 `ncu` 工具及 `ncu_report` Python 包。`ncu` 需要操作系统授予访问 GPU 性能计数器的权限（仅需配置一次，详见 [NVIDIA 官方说明](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)）：

```bash
cd /etc/modprobe.d
sudo vim ncu-permission.conf
# 在文件中写入：
options nvidia NVreg_RestrictProfilingToAdminUsers=0
sudo reboot # 重启使驱动参数生效
```

随后配置 `ncu_report` 所在的 `PYTHONPATH`：

```bash
export PYTHONPATH="/usr/local/cuda-12.9/nsight-compute-2025.2.1/extras/python:$PYTHONPATH"
```

若使用内联 CUDA 编译遇到 `libstdc++.so.6: version 'GLIBCXX_3.4.20' not found` 报错，可在运行 `eval.py` 前设置：

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
```

若 `popcorn-cli` 未自动加入 `PATH`：

```bash
sudo chown ubuntu:ubuntu ~/.bashrc
export PATH="<path_to_asst/target/release>:$PATH"
```

### 第 5 步：提交作业与查看 Profiling 报告

#### 提交命令格式

```bash
popcorn-cli submit --leaderboard <leaderboard_name> --mode <mode> <path_to_submission.py>
```

#### 命令行参数说明
- `--leaderboard`：各题目对应的排行榜名称。
- `--mode`：提交模式（四选一）：
  - `test`：仅验证数值正确性（不计入排行榜）；
  - `benchmark`：测量运行耗时（不计入排行榜）；
  - `leaderboard`：测量耗时并将结果提交至班级排行榜；
  - `profile`：使用 Nsight Compute 对内核进行性能剖析并返回指标摘要（完整 `.ncu-rep` 文件可从作业页面产物中下载）。
- `--output`：（可选）将返回的输出结果保存至指定文件而非直接打印至终端。

提交后终端会打印对应作业页面链接；在 `profile` 模式下，可从 GitHub Actions 页面下载完整 `.ncu-rep` 文件，并使用本地安装的 [NVIDIA Nsight Compute GUI](https://developer.nvidia.com/tools-overview/nsight-compute/get-started) 进行交互式微架构分析。

#### NCU 性能剖析摘要示例

开启 `profile` 模式后，系统会输出如下关键指标摘要（注：对于 `rk4` 仅报告前 20 个内核）。以下示例展示了一个**未能充分利用 GPU 硬件资源**的内核（请思考为何如此？）：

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

### 第 6 步：查看排行榜

使用 `--mode leaderboard` 提交后，可在 Ed 公布的班级排行榜链接中实时查看排名。

---

## 三、提交要求：数据驱动优化工作日志（Work Log）

本作业的核心评估对象是你运用课程核心原理进行**数据驱动性能优化（data-driven decision making）**的完整工程闭环。性能优化本质上是一个循环迭代过程：

1. 运行当前版本的代码；
2. 测量运行时间，并通过 Profiler 获取计算吞吐量与各级存储带宽利用率统计；
3. 结合对代码结构（数据依赖、访存模式）的理解与实测数据，提出关于性能瓶颈及改进方向的明确假设（**提高并行度、减少访存流量、隐藏访存延迟、缓解原子/共享资源竞争**）；
4. 编写并修改代码以验证该假设是否成立，评估是否真正获得加速。

> 注：本作业允许使用 LLM 辅助执行第 3 步与第 4 步；即便部分代码或诊断由你通过提示工程与 LLM 协作完成，工作日志中仍必须清晰呈现完整的技术推理链条。

### 工作日志第 1 部分：关键优化步骤记录

针对优化演进路径上的每一个关键版本，请说明：
- **代码架构**：在较高抽象层次清晰描述当前版本的结构设计（同时附带对应代码文件），例如：“我们将最外层循环分块并映射到 CUDA Thread Block，最内层循环由块内线程并行执行”；
- **实测性能**：明确给出该版本的运行时间（latency / runtime）；
- **其他观测指标**：列出你检查了哪些 Profiler 指标（如 DRAM/L2/L1/Compute 吞吐、命中率、流量等）；
- **测量结论**：基于上述数字得出了怎样的硬件瓶颈判断；
- **瓶颈假设**：你认为限制当前性能的根因是什么，如何推导出这一假设；
- **下一步设计**：该假设指引你对代码结构做出何种针对性改动。

无需事无巨细地记录每一次微小尝试，只需挑选最具代表性的里程碑步骤，抽象层级可参考你在 PA2、PA3、PA4 助教答疑（office hours）中讨论设计的粒度。

### 工作日志第 2 部分：停止优化的依据（Explain why you stopped）

在工作日志结尾，请明确说明**为什么在当前版本停止了进一步优化**：是因为时间限制，还是通过 Profiler 指标与硬件理论上限分析判定优化空间已经逼近极限？若基于数据分析停止，请详细阐述推理依据。

### 工作日志第 3 部分：LLM 使用反思（Did using LLMs help?）

如果你使用了 LLM 辅助开发，请复盘其具体作用：用于编写代码、头脑风暴优化思路，还是解读 Profiler 报告？并评价 LLM 助手是否真正带来帮助。

> **特别说明**：如果某个 LLM 仅凭简单提示（如“为 H100 优化这段代码”）就一步给出了极高性能的实现，你依然必须在工作日志中解释其性能原理以及为何难以继续提升；若确实遇到一步到位的情况，请联系课程组讨论后续安排（例如挑战第二道题目）。另一方面，通过多轮精心设计的 Prompt Engineering 与 LLM 协同迭代演进同样是极佳的完成方式——只需如实记录你的思考过程、关键 Prompt 与每步实测数据即可。

### 打包提交格式

请将最终成果打包为**单个 `.zip` 文件**提交，其中包含 **`handin.pdf`**（完整工作日志）以及日志中所描述各关键优化步骤对应的源码文件。

### 致谢

本作业评测基础设施构建于 GPU Mode 开源社区的 [Popcorn-CLI](https://github.com/gpu-mode/popcorn-cli) 与 [kernelbot](https://github.com/gpu-mode/kernelbot)，特此致谢。

---

## 四、评测框架与核心工具源码（`eval.py` 与 `utils.py`）

以下是所有题目共用的官方评测调度器 `problems/eval.py`（包含多进程隔离测试、L2 Cache 清空、自适应重复基准计时以及 13 项 NCU 硬件性能计数器解析逻辑）和数值校验工具 `problems/utils.py`。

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

## 五、题目 1：1D Occupancy Decoder Cross-Attention（`problems/1d-occupancy-decoder`）

### 5.1 问题规范（`README.md`）

模型定义位于 `model.py`。

#### 1. 为什么这个问题重要
- **工业界生产场景**：本解码器直接复现了 [Roblox 开源 3D 网格生成模型 Cube3D](https://github.com/Roblox/cube) 中的核心模块与真实张量尺寸——通过稠密 3D 查询点网格，从紧凑的潜变量编码（latent codes）中重建三维占据场（occupancy fields）。
- **前向流水线结构**：整个前向传播包含原始查询坐标嵌入（`MLPEmbedder`）、对潜变量特征的交叉注意力（`CrossAttention`）、层归一化（`LayerNorm`）以及最终占据值 logits 输出投影（`out_proj`）。
- **极端序列长度不对称**：查询序列长度（`250,000 × 768`）远远大于潜变量 Key/Value 长度（`1,024 × 768`）。相比之下，常规 FlashAttention 基准测试通常假设 $Q$ 与 $K/V$ 长度大致对称或仅轻度偏斜（如 `2k × 2k` 或 `4k × 1k`）。

#### 2. 张量形状流转与调用图
- **Queries**：`[B, 250k, 3]` $\rightarrow$ `MLPEmbedder` $\rightarrow$ `[B, 250k, 768]`
- **Latents**：`[B, 1024, 768]`
- **Cross-attention**：`queries × latents` $\rightarrow$ `[B, 250k, 768]`
- **LayerNorm + 输出投影**：`[B, 250k, 768]` $\rightarrow$ `[B, 250k, 1]`

#### 2.1 接口规范

**输入类型（`input_t`）**：
```python
input_t = Tuple[torch.Tensor, torch.Tensor, ModelWeights]
```

输入为一个三元组：
1. **`queries`**：`torch.Tensor`，形状 `[batch_size, num_queries, q_in_dim]`（3D 坐标典型值为 `q_in_dim=3`）；
2. **`latents`**：`torch.Tensor`，形状 `[batch_size, num_latents, width]`，供 queries 注意力查询的潜变量特征向量；
3. **`weights`**：`ModelWeights` 字典，包含全部 14 个权重与偏置张量：
   - **MLPEmbedder (`query_in`)**：
     - `query_in_in_layer_weight`：`[width, q_in_dim]`（第一层线性权重）
     - `query_in_in_layer_bias`：`[width]`（第一层线性偏置）
     - `query_in_out_layer_weight`：`[width, width]`（第二层线性权重）
     - `query_in_out_layer_bias`：`[width]`（第二层线性偏置）
   - **CrossAttention (`attn`)**：
     - `attn_c_q_weight`：`[width, width]`（Query 投影权重）
     - `attn_c_q_bias`：`[width]`（Query 投影偏置）
     - `attn_c_k_weight`：`[width, width]`（Key 投影权重）
     - `attn_c_k_bias`：`[width]`（Key 投影偏置）
     - `attn_c_v_weight`：`[width, width]`（Value 投影权重）
     - `attn_c_v_bias`：`[width]`（Value 投影偏置）
     - `attn_c_proj_weight`：`[width, width]`（输出投影权重）
     - `attn_c_proj_bias`：`[width]`（输出投影偏置）
   - **Output Projection (`out_proj`)**：
     - `out_proj_weight`：`[out_features, width]`（最终线性层权重，典型为 `[1, width]`）
     - `out_proj_bias`：`[out_features]`（最终线性层偏置，典型为 `[1]`）

**输出类型（`output_t`）**：
```python
output_t = torch.Tensor  # 形状: [batch_size, num_queries, 1]
```

**Python / Triton 提交函数签名**：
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

**CUDA（`.cu`）提交函数签名**：`wrap_cuda_submission.py` 会自动展开 `weights` 字典并将全部 14 个权重/偏置张量作为独立参数传入：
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

**关键精度与实现要求（CRITICAL）**：
- **所有张量（输入、权重、偏置及中间计算）均使用 `float16`（半精度）**；
- **例外：注意力中的 Softmax 运算必须在 `float32` 下计算以保证数值稳定性**：
  - 注意力分数可用 `float16`（或累加为 `float32`），但在执行 Softmax 前必须转为 `float32`；
  - 在 `float32` 下完成 Softmax 后再转换回 `float16`；
  - 这与 PyTorch 的 `scaled_dot_product_attention` 内部行为一致；
- 所有张量均位于 CUDA 设备上；
- 所有权重和偏置均由输入传入，切勿重新初始化或创建新权重；
- `LayerNorm` 层设置了 `elementwise_affine=False`（无学习参数，仅执行 `float32` 归一化并转回输入精度）；
- 输出必须与参考实现满足正确性校验（`rtol=1e-2, atol=1e-2`）。

#### 3. 参考资料与硬件背景（H100）
- FlashAttention 论文：<https://arxiv.org/abs/2205.14135>
- FlashAttention-3 博客与实现概览：<https://tridao.me/blog/2024/flash3/>
- Triton 官方教程：<https://triton-lang.org/main/getting-started/tutorials/index.html>
- NVIDIA H100 Hopper 架构白皮书：<https://resources.nvidia.com/en-us-tensor-core/nvidia-hopper-architecture>（即使 Triton 抽象掉了许多底层细节，理解 Tensor Core、MMA 形状与 TMA 仍有助于推导出最优的数据布局与流水线策略）。

#### 4. 助教（CA）基线与 Triton 尝试实测数据
全部测试配置：`batch_size=1`，`250k` queries，`1024` latents，`12` heads，`width=768`，硬件为 NVIDIA H100：

| 实现变体 | 延迟（ms） | 相对 PyTorch 加速比 |
| :--- | :--- | :--- |
| PyTorch `MLPEmbedder` + PyTorch `CrossAttention` | `7.399 ± 0.003` | `1.00×` |
| Triton `MLPEmbedder` + Triton `CrossAttention`（无融合） | `9.158 ± 0.005` | `0.81×`（慢 19%） |
| Triton `MLPEmbedder` + PyTorch `CrossAttention` | `7.277 ± 0.080` | `1.02×`（快 2%） |

> 注：将 Cross-Attention 移植到 Triton 耗时约 5–6 小时。

### 5.2 官方源码文件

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

#### `problems/1d-occupancy-decoder/task.py`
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

#### `problems/1d-occupancy-decoder/templates/template.cu`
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

#### `problems/1d-occupancy-decoder/templates/template.py`
```python
from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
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
    pass
```

#### `problems/1d-occupancy-decoder/wrap_cuda_submission.py`
```python
import os
from pathlib import Path
import sys

def create_submission_cu():
    """
    Creates submission_cu.py by reading submission.cu and wrapping it with inline CUDA compilation.
    """
    
    # Read CUDA source code from submission.cu file
    cuda_source_path = 'submission.cu'
    
    if not os.path.exists(cuda_source_path):
        raise FileNotFoundError(f"Could not find {cuda_source_path}")
    
    cuda_source_escaped = Path(cuda_source_path).read_text()
    assert len(sys.argv) > 1, "Please provide SUNet ID as an argument"
    kid = sys.argv[1]
    
    # Create the submission_cu.py content
    submission_cu_content = f'''import torch
from task import input_t, output_t
from torch.utils.cpp_extension import load_inline
import sys
import io

# CUDA source code loaded from submission.cu
cuda_source = """
{cuda_source_escaped}
"""

# C++ header declaration
cpp_source = """
#include <torch/extension.h>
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
"""

# Ensure stdout and stderr exist
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

cuda_module = load_inline(
    name='submission_cuda_1d_occupancy_decoder_{kid}',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['custom_kernel'],
    verbose=True,  # Enable verbose to see compilation details
    # with_cuda=True,
    # build_directory=".",
)

def custom_kernel(data: input_t) -> output_t:
    # Occupancy decoder input_t: (queries, latents, weights)
    queries, latents, weights = data
    # For CUDA, we need to pass all weights as separate arguments
    # Extract weights from dictionary
    return cuda_module.custom_kernel(
        queries, latents,
        weights['query_in_in_layer_weight'],
        weights['query_in_in_layer_bias'],
        weights['query_in_out_layer_weight'],
        weights['query_in_out_layer_bias'],
        weights['attn_c_q_weight'],
        weights['attn_c_q_bias'],
        weights['attn_c_k_weight'],
        weights['attn_c_k_bias'],
        weights['attn_c_v_weight'],
        weights['attn_c_v_bias'],
        weights['attn_c_proj_weight'],
        weights['attn_c_proj_bias'],
        weights['out_proj_weight'],
        weights['out_proj_bias'],
    )
'''
    
    # Write to submission_cu.py
    output_path = 'submission.py'
    with open(output_path, 'w') as f:
        f.write(submission_cu_content)
    
    print(f"✓ Created {output_path} successfully!")
    print(f"  Read CUDA source from: {cuda_source_path}")


if __name__ == "__main__":
    create_submission_cu()
```

---

## 六、题目 2：FlashAttention（`problems/flashattention`）

### 6.1 问题规范（`README.md`）

#### 1. 为什么这个问题重要
标准自注意力机制随序列长度的扩展性极差，已成为现代大语言模型（LLM）的主要性能瓶颈：
- **复杂度问题**：标准注意力具有 $O(N^2)$ 的计算与显存空间复杂度；
- **存储墙问题（Memory Wall）**：像 H100 这样的现代 GPU 拥有海量算力，但显存带宽相对受限。标准注意力属于**访存受限（memory-bound）**算子——它在高带宽显存（HBM）与片上 SRAM 之间搬运数据所耗费的时间远超实际算术计算时间。

FlashAttention 通过 **I/O 感知（IO-aware）** 算法设计解决上述挑战：将数据尽可能常驻于高速片上 SRAM，大幅削减 HBM 读写次数、提升数据局部性、让计算单元持续保持饱和，从而带来数量级的端到端性能提升。

#### 2. FlashAttention 核心思想
FlashAttention 通过在 GPU 有限的片上 SRAM 内逐块（block by block）计算输出结果，彻底避免了在 HBM 中显式物化完整的 $N \times N$ 注意力分数矩阵：
1. **分块（Tiling）**：从 HBM 分批加载 $Q$、$K$、$V$ 的小块至 SRAM，在片上完成局部注意力计算；
2. **算子融合（Fusion）**：不再将完整的 $N \times N$ 注意力矩阵写回 HBM 再重新读取，而是将 $QK^T$、缩放、Softmax 与 $PV$ 乘法全部融合在单个内核内部完成；
3. **在线 Softmax（Online Softmax）**：利用滚动统计量（逐行最大值 $m_i$ 与指数累加和 $l_i$）跨分块增量更新归一化系数，无需一次性在内存中保留整行分数。

**推荐阅读**：
- *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* — Tri Dao et al.（[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)）
- [From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf)（[FlashInfer](https://github.com/flashinfer-ai/flashinfer) 作者编写的 UW 课程讲义）

#### 3. 输入/输出接口与测试协议
可使用原生 CUDA 或任意 DSL（封装为 PyTorch 扩展）实现，输入张量均为 **FP16** 格式：
- **`Q`（Query）**：形状 $(B, N, S, D)$
- **`K`（Key）**：形状 $(B, N, S, D)$
- **`V`（Value）**：形状 $(B, N, S, D)$

其中 $B$ 为批大小（batch size），$N$ 为注意力头数（number of heads），$S$ 为序列长度（sequence length），$D$ 为单头维度（head dimension）。

- **输出 `O`（Output）**：形状 $(B, N, S, D)$，数学定义为：

$$O = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{D}}\right) V$$

`test_cases/test.txt` 中提供 3 组输入规模：建议在本地使用较小规模调试正确性，远程 H100 服务器仅使用最大规模进行正式 Benchmark 与 Profiling（本地显存较小的机器运行最大配置可能触发 OOM）。正确性容差为 `rtol=1e-2, atol=1e-2`。

#### 4. 官方性能参考

| 配置 $(B, N, S, D)$ | 实现方式 | 延迟（ms） | 相对基线加速比 |
| :--- | :--- | :--- | :--- |
| **Small** $(1, 64, 1024, 128)$（RTX 5090） | PyTorch (Reference) | `0.61` | `1.0×` |
| | **PyTorch (FlashAttention)** | **`0.23`** | **`2.6×`** |
| **Medium** $(2, 64, 4096, 128)$（RTX 5090） | PyTorch (Reference) | `24.7` | `1.0×` |
| | **PyTorch (FlashAttention)** | **`6.3`** | **`3.9×`** |
| **Large** $(4, 64, 8192, 128)$（H100） | PyTorch (Reference) | `127` | `1.0×` |
| | **PyTorch (FlashAttention)** | **`28`** | **`4.5×`** |

### 6.2 官方源码文件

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

#### `problems/flashattention/task.py`
```python
from typing import TypedDict, TypeVar, Tuple
import torch

input_t = TypeVar("input_t", bound=Tuple[torch.Tensor, torch.Tensor, torch.Tensor])
output_t = TypeVar("output_t", bound=torch.Tensor)


class TestSpec(TypedDict):
    batch_size: int
    num_heads: int
    seq_len: int
    head_dim: int
    seed: int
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

#### `problems/flashattention/templates/template.py`
```python
import torch.nn.functional as F

from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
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
    output = F.scaled_dot_product_attention(q, k, v)
    return output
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

#### `problems/flashattention/wrap_cuda_submission.py`
```python
import os
from pathlib import Path
import sys

def create_submission():
    """
    Creates submission.py by reading submission.cu and wrapping it
    with inline CUDA compilation logic via torch.utils.cpp_extension.load_inline.
    """

    # 1. Read CUDA source code
    cuda_source_path = "submission.cu"

    if not os.path.exists(cuda_source_path):
        raise FileNotFoundError(f"Could not find {cuda_source_path}")

    # Read text
    raw_cuda_source = Path(cuda_source_path).read_text()
    assert len(sys.argv) > 1, "Please provide SUNet ID as an argument"
    kid = sys.argv[1]

    # 2. Define the content for the new submission.py file
    submission_content = f'''import torch
from task import input_t, output_t
from torch.utils.cpp_extension import load_inline
import sys
import io

# ------------------------------------------------------
# 1. CUDA Source Code (Injected automatically)
# ------------------------------------------------------
cuda_source = """
{raw_cuda_source}
"""

# ------------------------------------------------------
# 2. C++ Header Declaration
# ------------------------------------------------------
# This signature must match the C++ function in the .cu file
cpp_source = """
#include <torch/extension.h>
torch::Tensor flash_attention_forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V);
"""

# ------------------------------------------------------
# 3. JIT Compilation
# ------------------------------------------------------
# Ensure stdout/stderr exist to prevent load_inline issues in some environments (e.g. Colab/Jupyter)
if sys.stdout is None: sys.stdout = io.StringIO()
if sys.stderr is None: sys.stderr = io.StringIO()

# print("Compiling FlashAttention CUDA kernel... (This may take a moment)")

cuda_module = load_inline(
    name='flash_attention_cuda_{kid}',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['flash_attention_forward'],
    verbose=True,        # Print compilation log
    # with_cuda=True,
    # extra_cuda_cflags=["-O2"]
)
# print("Compilation complete.")

# ------------------------------------------------------
# 4. Python Wrapper
# ------------------------------------------------------
def custom_kernel(data: input_t) -> output_t:
    """
    Wrapper function to call the compiled CUDA kernel.

    Args:
        data: tuple of (Q, K, V)
            Q: (batch_size, num_heads, seq_len, head_dim)
            K: (batch_size, num_heads, seq_len, head_dim)
            V: (batch_size, num_heads, seq_len, head_dim)
    Returns:
        Output tensor of shape (batch_size, num_heads, seq_len, head_dim)
    """
    q, k, v = data
    # Ensure inputs are fp16 and on CUDA
    q = q.half().cuda()
    k = k.half().cuda()
    v = v.half().cuda()

    return cuda_module.flash_attention_forward(q, k, v)

'''

    # 3. Write the generated content to submission.py
    output_path = "submission.py"
    with open(output_path, "w") as f:
        f.write(submission_content)

    print(f"✓ Created {output_path} successfully!")
    print(f"  Read CUDA source from: {cuda_source_path}")


if __name__ == "__main__":
    create_submission()
```

---

## 七、题目 3：多通道直方图（`problems/histogram`）

### 7.1 问题规范（`README.md`）

高效的多通道直方图统计（Multi-channel Histogram）是众多 GPU 负载中的基础原语。当大量线程与通道同时竞争更新相同的直方图桶（bins）时，朴素实现会遭受严重的**原子操作竞争（atomic contention）**与糟糕的内存访问模式。优化此算子集中考察了 GPU 编程的核心概念：并行度拆分、共享内存私有化（privatization）与同步机制。一个设计优良的直方图内核可作为图像处理、特征提取与数据预处理等下游任务的高性能基石。

#### 输入
- **`num_bins`**：直方图桶的数量；
- **`array`**：形状为 **`[length, num_channels]`**、`dtype=uint8` 的张量，包含 `[0, num_bins - 1]` 范围内的整数值。

**基准测试参数**：
- `num_bins`：`256`
- `array` 形状：`[1048576, 512]`

#### 输出
- **`histogram`**：形状为 **`[num_channels, num_bins]`**、`dtype=int32` 的张量，其中 `histogram[c][b]` 表示值 `b` 在通道 `c` 中出现的次数。

**基准测试输出形状**：`[512, 256]`。

简而言之，内核需为输入张量的每个通道分别统计该通道所有元素的离散频数分布。

### 7.2 官方源码文件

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

#### `problems/histogram/task.py`
```python
from typing import TypedDict, TypeVar, Tuple
import torch

input_t = TypeVar( "input_t", bound=Tuple[torch.Tensor, float, float, float, float, int])
output_t = TypeVar("output_t", bound=torch.Tensor)


class TestSpec(TypedDict):
    grid_size: int
    n_steps: int
    seed: int
```

#### `problems/histogram/templates/template.cu`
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

#### `problems/histogram/wrap_cuda_submission.py`
```python
import os
from pathlib import Path
import sys

def create_submission_cu():
    """
    Creates submission.py by reading submission.cu and wrapping it with inline CUDA compilation.
    """
    
    # Read CUDA source code from submission.cu file
    cuda_source_path = 'submission.cu'
    
    if not os.path.exists(cuda_source_path):
        raise FileNotFoundError(f"Could not find {cuda_source_path}")
    
    cuda_source_escaped = Path(cuda_source_path).read_text()

    # kid = uuid.uuid4().hex
    # print(f"KID: {kid}")
    assert len(sys.argv) > 1, "Please provide SUNet ID as an argument"
    kid = sys.argv[1]
    # Create the submission_cu.py content
    submission_cu_content = f'''import torch
from task import input_t, output_t
from torch.utils.cpp_extension import load_inline
import sys
import io

# CUDA source code loaded from submission.cu
cuda_source = """
{cuda_source_escaped}
"""

# C++ header declaration
cpp_source = """
#include <torch/extension.h>
torch::Tensor histogram_kernel(torch::Tensor data, int num_bins);
"""

# Ensure stdout and stderr exist
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

cuda_module = load_inline(
    name='submission_cuda_histogram_{kid}',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['histogram_kernel'],
    verbose=True,  # Enable verbose to see compilation details
    # with_cuda=True,
    # build_directory=".",
)

def custom_kernel(data: input_t) -> output_t:
    """
    Wrapper function matching the required signature.
    
    Args:
        data: Tuple of (array, num_bins) where:
            array:    Tensor of shape [length, num_channels] with integer values in [0, num_bins-1]
            num_bins: Number of bins for the histogram
    
    Returns:
        histogram: Tensor of shape [num_channels, num_bins] containing histogram counts for each channel
    """

    array, num_bins = data
    
    if not array.is_cuda:
        array = array.cuda()
    
    # Call CUDA kernel
    histogram = cuda_module.histogram_kernel(array, num_bins)

    return histogram
'''
    
    # Write to submission_cu.py
    output_path = 'submission.py'
    with open(output_path, 'w') as f:
        f.write(submission_cu_content)
    
    print(f"✓ Created {output_path} successfully!")
    print(f"  Read CUDA source from: {cuda_source_path}")


if __name__ == "__main__":
    create_submission_cu()
```

---

## 八、题目 4：3D 热传导方程 RK4 求解器（`problems/rk4`）

### 8.1 问题规范（`README.md`）

本题要求复现并加速一个结合**高阶有限差分拉普拉斯算子（high-order finite-difference Laplacian）**与**经典四阶龙格-库塔（RK4）时间积分**的三维热传导方程求解器。起点为纯 PyTorch 实现 `reference.py`，用于性能对比与数值正确性校验。这是一道经典的**科学计算基准题**，重点训练三维模板访存优化、共享内存/寄存器复写以及时间步推进融合策略。

#### 1. 物理与数学背景

求解均匀笛卡尔网格上的**三维热传导方程（3D Heat Equation）**：

$$\frac{\partial u}{\partial t} = \alpha \nabla^2 u$$

其中：
- $u = u(t, x, y, z)$ 为温度场（或任意标量场）；
- $\alpha$ 为常数热扩散系数；
- $\nabla^2 u = \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} + \frac{\partial^2 u}{\partial z^2}$ 为拉普拉斯算子，衡量某一点温度相对其邻域的曲率差异；
- 离散三维场张量形状为 $(N_z, N_y, N_x)$，空间网格步长为 $(h_x, h_y, h_z)$。

给定初始场 $u_0$，求解器按类 CFL 稳定性条件确定时间步长 $\Delta t$，并向前推进 `n_steps` 个 RK4 时间步。

#### 2. 空间离散化：8 阶精度 25 点三维模板

本题使用**三维 8 阶精度中心有限差分**近似二阶导数：每个坐标轴方向访问中心点两侧各 4 个邻居（半径 $r = 4$），共构成 **25 点模板（Stencil）**（1 个中心点 + 6 个方向 × 4 个邻居 = 25 点）。

![2 阶精度 7 点 3D 有限差分模板示意图（左对照：中心点与 ±x/±y/±z 各 1 个邻点，来源 ICA2016-0561）](/assets/images/asst5_rk4_1_o_3d_fd.png)

![8 阶精度 25 点 3D 有限差分模板示意图（本题规范：中心点与 ±x/±y/±z 6 个方向各 4 个邻点，来源 ICA2016-0561）](/assets/images/asst5_rk4_4o_3d.png)

差分系数来自标准半径-4、8 阶精度中心有限差分表（[Fornberg 1988, Table 1](https://doi.org/10.1090/S0025-5718-1988-0935077-0)），记 $C_n$ 为距中心点距离为 $\pm n$ 的点权重：

| 系数 | 精确分数值 |
| :--- | :--- |
| $C_0$ | $-205 / 72$ |
| $C_1$ | $+8 / 5$ |
| $C_2$ | $-1 / 5$ |
| $C_3$ | $+8 / 315$ |
| $C_4$ | $-1 / 560$ |

> **边界条件说明（Boundary Handling）**：  
> 距离任意边界 4 个网格单元以内的点（即任意维度索引 `< 4` 或 `>= N - 4`）在时间推进过程中**不更新**，视为固定 Dirichlet 边界条件——直接保持初始输入值不变。

#### 3. 时间积分：经典四阶龙格-库塔法（Classical RK4）

完成空间离散后，每个网格点演化为常微分方程 $\frac{du}{dt} = \alpha \nabla^2 u$。经典 RK4 在每个时间步 $\Delta t$ 内评估 4 个阶段（stages）的斜率以获得 $O(\Delta t^4)$ 四阶时间精度：

- **$k_1$**：时间区间**起点**处的斜率，直接对当前状态 $u_n$ 求拉普拉斯算子；
- **$k_2$**：区间**中点**处的斜率，先用 $k_1$ 前进半步构造中间状态，再求拉普拉斯算子；
- **$k_3$**：区间**中点**处的修正斜率，改用更精确的 $k_2$ 前进半步构造中间状态，再求拉普拉斯算子；
- **$k_4$**：区间**终点**处的斜率，用 $k_3$ 前进整步到达终点状态并求拉普拉斯算子。

![经典 RK4 四阶段斜率采样示意图（展示 $k_1, k_2, k_3, k_4$ 在单个时间步内的采样点与加权方向，图源 HilberTraum / Wikipedia CC BY-SA 4.0）](/assets/images/asst5_rk4_Runge-Kutta_slopes.png)

完整单步 RK4 递推公式如下：

$$
\begin{aligned}
k_1 &= \alpha \, \nabla^2(u_n) \\
k_2 &= \alpha \, \nabla^2\!\left(u_n + \tfrac{\Delta t}{2} k_1\right) \\
k_3 &= \alpha \, \nabla^2\!\left(u_n + \tfrac{\Delta t}{2} k_2\right) \\
k_4 &= \alpha \, \nabla^2\!\left(u_n + \Delta t \, k_3\right) \\
u_{n+1} &= u_n + \frac{\Delta t}{6}\left(k_1 + 2k_2 + 2k_3 + k_4\right)
\end{aligned}
$$

#### 4. 官方性能基线与精度要求

| 网格规模（`grid_size`） | 时间步数（`n_steps`） | PyTorch 基线（ms） | 朴素 Triton（ms） | 朴素 CUDA（ms） |
| :--- | :--- | :--- | :--- | :--- |
| `600`（$600^3$） | `10` | `1458 ± 3 ms` | `317 ± 3 ms` | `148 ± 1 ms` |

**数值精度要求（严格）**：评测框架要求最终输出三维场与参考实现在 **`rtol=1e-6`, `atol=1e-6`** 容差内精确一致（FP32 全精度）。

### 8.2 官方源码文件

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

#### `problems/rk4/task.py`
```python
from typing import TypedDict, TypeVar, Tuple
import torch

input_t = TypeVar( "input_t", bound=Tuple[torch.Tensor, float, float, float, float, int])
output_t = TypeVar("output_t", bound=torch.Tensor)


class TestSpec(TypedDict):
    grid_size: int
    n_steps: int
    seed: int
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

#### `problems/rk4/wrap_cuda_submission.py`
```python
import os
from pathlib import Path
import sys

def create_submission_cu():
    """
    Creates submission.py by reading submission.cu and wrapping it with inline CUDA compilation.
    """
    
    # Read CUDA source code from submission.cu file
    cuda_source_path = 'submission.cu'
    
    if not os.path.exists(cuda_source_path):
        raise FileNotFoundError(f"Could not find {cuda_source_path}")
    
    cuda_source_escaped = Path(cuda_source_path).read_text()

    assert len(sys.argv) > 1, "Please provide SUNet ID as an argument"
    kid = sys.argv[1]
    # Create the submission.py content
    submission_cu_content = f'''import torch
from task import input_t, output_t
from torch.utils.cpp_extension import load_inline
import sys
import io

# CUDA source code loaded from submission.cu
cuda_source = """
{cuda_source_escaped}
"""

# C++ header declaration
cpp_source = """
#include <torch/extension.h>
torch::Tensor custom_kernel(torch::Tensor u0,
            float alpha,
            float hx,
            float hy,
            float hz,
            int n_steps);
"""

# Ensure stdout and stderr exist
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

try:
    cuda_module = load_inline(
        name='submission_cuda_rk4_{kid}',
        cpp_sources=cpp_source,
        cuda_sources=cuda_source,
        functions=['custom_kernel'],
        verbose=True,
        # with_cuda=True,
        # build_directory=".",  # Cache compiled modules here
    )
except Exception as e:
    print("\\n====== CUDA Extension Build Error ======\\n")
    print(e)                     # short error
    print("\\n====== Full Traceback ======\\n")
    import traceback
    traceback.print_exc()        # full Python traceback
    raise  

def custom_kernel(data: input_t) -> output_t:
    # RK4 assignment input_t: (u0, alpha, hx, hy, hz, n_steps)
    u0, alpha, hx, hy, hz, n_steps = data
    return cuda_module.custom_kernel(
        u0,
        alpha,
        hx,
        hy,
        hz,
        n_steps,
    )
'''
    
    # Write to submission.py
    output_path = 'submission.py'
    with open(output_path, 'w') as f:
        f.write(submission_cu_content)
    
    print(f"✓ Created {output_path} successfully!")
    print(f"  Read CUDA source from: {cuda_source_path}")


if __name__ == "__main__":
    create_submission_cu()
```

---

## 九、题目 5：SwiGLU 门控激活算子（`problems/swiglu`）

### 9.1 问题规范（`README.md`）

**SwiGLU（Swish-Gated Linear Unit）** 是现代大语言模型（如 LLaMA、PaLM、Qwen、DeepSeek 等 Transformer 架构）前馈网络（FFN）中广泛使用的门控激活算子，作为早期 GLU 变体的改进引入。

其数学定义如下：

$$\text{SwiGLU}(x, W, V, b, c, \beta) = \text{Swish}(xW + b) \odot (xV + c)$$

其中逐元素激活函数 $\text{Swish}(z) = z \cdot \sigma(\beta z) = \frac{z}{1 + e^{-\beta z}}$。

#### 输入
- **`x`**：输入张量，形状 `[batch_size, seq_len, in_features]`（`float32`）
- **`W`**：门控分支权重矩阵，形状 `[in_features, hidden_size]`（`float32`）
- **`V`**：数值分支权重矩阵，形状 `[in_features, hidden_size]`（`float32`）
- **`b`**：门控分支偏置向量，形状 `[hidden_size]`（`float32`）
- **`c`**：数值分支偏置向量，形状 `[hidden_size]`（`float32`）
- **`beta`**：Swish 激活缩放标量（标准测试为 `1.0`）

#### 输出
- 输出张量，形状 `[batch_size, seq_len, hidden_size]`（`float32`，容差 `rtol=1e-2, atol=1e-2`）。

**参考文献**：[Searching for Activation Functions (arXiv:1710.05941v1)](https://arxiv.org/pdf/1710.05941v1)。

### 9.2 官方源码文件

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

#### `problems/swiglu/task.py`
```python
from typing import TypedDict, TypeVar, Tuple
import torch

input_t = TypeVar( "input_t", bound=Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float])
output_t = TypeVar("output_t", bound=torch.Tensor)

class TestSpec(TypedDict):
    batch_size: int
    in_features: int
    hidden_size: int
    seed: int
    seq_len: int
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

#### `problems/swiglu/wrap_cuda_submission.py`
```python
import os
from pathlib import Path
import sys

def create_submission_cu():
    """
    Creates submission_cu.py by reading submission.cu and wrapping it with inline CUDA compilation.
    """
    
    # Read CUDA source code from submission.cu file
    cuda_source_path = 'submission.cu'
    
    if not os.path.exists(cuda_source_path):
        raise FileNotFoundError(f"Could not find {cuda_source_path}")
    
    cuda_source_escaped = Path(cuda_source_path).read_text()

    assert len(sys.argv) > 1, "Please provide SUNet ID as an argument"
    kid = sys.argv[1]
    # Create the submission_cu.py content
    submission_cu_content = f'''import torch
from task import input_t, output_t
from torch.utils.cpp_extension import load_inline
import sys
import io

# CUDA source code loaded from submission.cu
cuda_source = """
{cuda_source_escaped}
"""

# C++ header declaration
cpp_source = """
#include <torch/extension.h>
torch::Tensor custom_kernel(
    torch::Tensor x,
    torch::Tensor W,
    torch::Tensor V,
    torch::Tensor b,
    torch::Tensor c,
    float beta
);
"""

# Ensure stdout and stderr exist
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

cuda_module = load_inline(
    name='submission_cuda_swiglu_{kid}',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['custom_kernel'],
    verbose=True,  # Enable verbose to see compilation details
    # with_cuda=True,
    # build_directory=".",
)

def custom_kernel(data: input_t) -> output_t:
    # SwiGLU input_t: (x, W, V, b, c, beta)
    x, W, V, b, c, beta = data
    return cuda_module.custom_kernel(
        x,
        W,
        V,
        b,
        c,
        beta,
    )
'''
    
    # Write to submission_cu.py
    output_path = 'submission.py'
    with open(output_path, 'w') as f:
        f.write(submission_cu_content)
    
    print(f"✓ Created {output_path} successfully!")
    print(f"  Read CUDA source from: {cuda_source_path}")


if __name__ == "__main__":
    create_submission_cu()
```
