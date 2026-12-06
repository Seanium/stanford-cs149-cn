本实验对应 Stanford CS149 官方编程作业 **Assignment 2：从零构建高性能多线程任务执行库（Building A Task Execution Library from the Ground Up）**（总分 100 分：Part A 50 分、Part B 40 分、实验报告 Writeup 10 分）。本页完整译介官方实验手册、AWS 云端测试环境配置指南、测试基准套件说明、C++ 并发同步入门教程，并原样保留全部官方接口与 Starter Code 源码。

## 实验概述（Overview）

每个人都希望任务能尽可能快地执行完毕，而在本实验中，你将亲手实现一个 C++ 任务执行库，使应用程序提交的任务能够在多核 CPU 上以尽可能高的效率并行运行。

在实验的第一部分（**Part A**），你将实现支持**批量数据并行启动（Bulk / Data-Parallel Task Launch）**的任务执行库，一次调用即可并行启动同一任务的大量实例。这一功能类似于你在 Assignment 1 中用于跨核并行的 ISPC 任务启动原语（`launch[N] myISPCFunction()`）。

在实验的第二部分（**Part B**），你将扩展任务运行时系统，使其能够执行更为复杂的**任务图（Task Graphs）**——某些任务的执行依赖于其他任务产生的结果。这些依赖关系约束了哪些任务可以被调度系统安全地并发执行。在并行机器上调度数据并行任务图是众多主流并行运行时系统的核心能力，涵盖 Intel Threading Building Blocks（TBB）、Apache Spark，以及 PyTorch、TensorFlow 等现代深度学习框架。

本实验要求你掌握并实践以下核心系统技能：

- 使用线程池（Thread Pool）管理并发任务执行；
- 利用互斥锁（Mutex）与条件变量（Condition Variable）等同步原语编排工作线程（Worker Threads）的协作；
- 实现能够严格遵守任务图依赖约束的任务调度器（Task Scheduler）；
- 深入理解不同工作负载（Workload）的性能特征，从而做出高效的调度决策。

官方强烈建议先阅读本页收录的 **C++ 并发同步入门教程（`tutorial/README.md` 与 `tutorial/tutorial.cpp`）**，并查阅 **测试基准说明（`tests/README.md`）**，以全面了解你的任务库需要支撑的工作负载特征。

### 之前写过线程池？为什么还要再写一次

你可能已经在 CS107 或 CS111 等先修课程中实现过线程池或任务调度器。但本实验提供了一个独特的系统级视角：你将依次实现**多个版本的任务执行库**——包括不使用线程池的串行与按需创建线程版本，以及采用不同等待策略的线程池版本。通过在多样化的基准负载上对比这些调度策略的实测性能，你将深刻理解并行运行时系统中每一项核心设计权衡背后的硬件与操作系统代价。

---

## 环境配置与 AWS 云端指南（Environment Setup & `cloud_readme.md`）

**官方评分环境为 Amazon AWS `c7g.4xlarge` 实例（16 核 ARM Graviton3）**。所有性能测试与最终评分均在该机型上执行，因此在提交前务必在 AWS 虚拟机上完成功能验证与性能调优。

- 官方 Starter Code 下载地址：`https://github.com/stanford-cs149/asst2/archive/refs/heads/master.zip`
- **重要警告**：**严禁修改官方提供的 `Makefile`**，否则可能导致自动评分脚本运行失败。

### AWS 虚拟机创建与使用流程（`cloud_readme.md` 完整指南）

1. **创建 EC2 实例**：登录 AWS EC2 控制台（`us-west-2` 区域），点击 `Launch instance`。建议大部分开发工作在本地或 Myth 机器上完成，仅在性能调优与最终测试阶段使用 AWS 实例。
2. **选择系统镜像（AMI）**：选择 `Ubuntu Server 24.04 LTS (HVM), SSD Volume Type`。
3. **选择实例规格（Instance Type）**：
   - 性能测试与评分基准机型：**`c7g.4xlarge`**（16 个 CPU 核心，费用约 **0.58 美元/小时**；如果整天忘记关机，将消耗 **13.92 美元/天** 的学生配额）。
   - 日常功能调试的高性价比替代机型：**`c7g.xlarge`**（4 个 CPU 核心）。
4. **配置磁盘容量**：将根卷大小调整为 **64 GB**，以便容纳实验所需的工具链与软件包。
5. **创建并下载 SSH 密钥对**：在 `Key pair (login)` 栏点击 `Create a new key pair`，下载 `<key_name>.pem` 文件并启动实例。
6. **通过 SSH 连接实例**：在实例页面点击 `Connect` 获取公网 IPv4 DNS 名称，设置密钥权限后登录：

```bash
chmod 400 path/to/key_name.pem
ssh -i path/to/key_name.pem ubuntu@<public_dns_name>
```

7. **安装编译与运行依赖**：

```bash
sudo apt update
sudo apt install make g++ python3   # 必需依赖
sudo apt install vim                # 可选编辑器
```

8. **代码同步与版本控制**：将 Starter Code 下载到本地并初始化**私有（private）Git 仓库**，再在 AWS 虚拟机中克隆该仓库。如确需手动拷贝单个文件，可使用 `scp`（不建议替代 Git）：

```bash
scp -i path/to/key_name.pem ubuntu@<public_dns_name>:/path/to/file /path/to/local_file
```

9. **及时关机（Stop Instance）**：使用完毕后，务必在 AWS 控制台选择 `Instance state -> Stop instance`，或在虚拟机终端执行 `sudo shutdown -P now`。注意：**Terminate（终止）会永久删除实例与全部数据，Stop（停止）则保留磁盘文件且不再按小时计收算力费**。

---

## Part A：同步批量任务启动（Synchronous Bulk Task Launch）

在 Assignment 1 中，你使用 ISPC 的任务启动原语来并行触发 $N$ 个任务实例（`launch[N] myISPCFunction()`）。在 Part A 中，你将在自己的 C++ 任务执行库中实现同类能力。

首先阅读 `part_a/itasksys.h` 中的抽象基类 `ITaskSystem`，其核心同步接口定义为：

```cpp
virtual void run(IRunnable* runnable, int num_total_tasks) = 0;
```

`run()` 负责执行指定任务的 `num_total_tasks` 个实例。由于单次函数调用会触发大批任务执行，官方将每次调用 `run()` 称为一次**批量任务启动（Bulk Task Launch）**。

Starter Code 中的 `TaskSystemSerial::run()` 给出了正确但串行的参考实现，展示了任务系统如何通过 `IRunnable` 接口调用具体任务：每次调用 `IRunnable::runTask(task_id, num_total_tasks)` 时，任务系统传入当前任务编号 `task_id`（范围为 `0` 到 `num_total_tasks - 1`）以及本次批量启动的总任务数 `num_total_tasks`，任务实现据此计算自身应处理的数据分片。

`run()` 的一条核心语义要求是**与调用线程严格同步（Synchronous）**：当 `run()` 返回调用者时，任务系统必须保证本次批量启动中的**所有任务**均已彻底执行完毕。串行实现由于全部在调用线程上执行，天然满足该约束。

### 运行测试与性能评估框架（Running Tests）

Starter Code 附带了完整的应用测试套件（详细说明见下文 `tests/README.md`，测试定义见 `tests/tests.h`）。通过编译后的 `runtasks` 可执行文件运行单个测试，例如在 16 线程配置下运行 `mandelbrot_chunked`：

```bash
./runtasks -n 16 mandelbrot_chunked
```

不同测试具备截然不同的计算与调度特征：有的单任务计算极轻，有的计算密集；有的每次启动包含大量任务，有的任务数极少；有的各任务工作量均衡，有的则高度不均。

- **调试提示**：`simple_test_sync` 是一个极小规模的正确性调试用例（见 `tests/tests.h` 中的 `simpleTest`），不用于性能评估，但非常适合配合打印日志或 GDB/LLDB 断点排查并发错误。
- **命令行参数**：
  - `-n <INT>`：指定任务系统最多可使用的线程数（在 AWS `c7g.4xlarge` 上设为 16 以匹配 16 个硬件执行上下文）。
  - `-i <INT>`：性能计时重复次数。`./runtasks` 会多次运行并取**最小耗时（minimum runtime）**以滤除系统抖动噪声。
  - `-?` / `-h`：查看完整帮助信息与所有可用测试名。
- **自定义测试**：官方要求至少自行编写一个测试（用于验证正确性或性能）。你可以基于 `tests/tests.h` 中预留的 `class YourTask` 与 `yourTest()` 骨架扩展，并将新测试添加到 `tests/main.cpp` 的测试函数表与名称表中，同时更新 `n_tests`。（注意：你无法重新编译官方预编译参考二进制文件来运行自定义测试。）

官方同时提供了用于自动评分的 Python 测试框架 `tests/run_test_harness.py`：

```bash
python3 ../tests/run_test_harness.py
```

命令行选项如下：

```text
usage: run_test_harness.py [-h] [-n NUM_THREADS]
                           [-t TEST_NAMES [TEST_NAMES ...]] [-a]

Run task system performance tests

optional arguments:
  -h, --help            show this help message and exit
  -n NUM_THREADS, --num_threads NUM_THREADS
                        Max number of threads that the task system can use. (16 by default)
  -t TEST_NAMES [TEST_NAMES ...], --test_names TEST_NAMES [TEST_NAMES ...]
                        List of tests to run
  -a, --run_async       Run async tests
```

运行示例与性能对比报告格式如下：

```text
>>> python3 ../tests/run_test_harness.py -t super_light super_super_light
================================================================================
Running task system grading harness... (2 total tests)
  - Detected CPU with 16 execution contexts
  - Task system configured to use at most 16 threads
================================================================================
================================================================================
Executing test: super_super_light...
Reference binary: ./runtasks_ref_linux
Results for: super_super_light
                                        STUDENT   REFERENCE   PERF?
[Serial]                                9.053     9.022       1.00  (OK)
[Parallel + Always Spawn]               8.982     33.953      0.26  (OK)
[Parallel + Thread Pool + Spin]         8.942     12.095      0.74  (OK)
[Parallel + Thread Pool + Sleep]        8.97      8.849       1.01  (OK)
================================================================================
Executing test: super_light...
Reference binary: ./runtasks_ref_linux
Results for: super_light
                                        STUDENT   REFERENCE   PERF?
[Serial]                                68.525    68.03       1.01  (OK)
[Parallel + Always Spawn]               68.178    40.677      1.68  (NOT OK)
[Parallel + Thread Pool + Spin]         67.676    25.244      2.68  (NOT OK)
[Parallel + Thread Pool + Sleep]        68.464    20.588      3.33  (NOT OK)
================================================================================
Overall performance results
[Serial]                                : All passed Perf
[Parallel + Always Spawn]               : Perf did not pass all tests
[Parallel + Thread Pool + Spin]         : Perf did not pass all tests
[Parallel + Thread Pool + Sleep]        : Perf did not pass all tests
```

报告中的 `PERF` 值为**学生实现耗时与官方参考实现耗时的比值**（$\text{PERF} = T_{\text{student}} / T_{\text{ref}}$），因此小于 `1.00` 表示你的实现快于官方参考实现。

- **平台二进制说明**：本地 Apple Silicon Mac 使用 `runtasks_ref_osx_arm`，Intel Mac 使用 `runtasks_ref_osx_x86`；而最终 AWS 评分环境使用 **`runtasks_ref_linux_arm`**。

### Part A 实现任务分解（`part_a/tasksys.cpp` & `part_a/tasksys.h`）

在 `part_a/` 目录下，你需要循序渐进地实现以下三个复杂度与性能逐级提升的任务系统类（并与 `part_a/runtasks_ref_*` 对比），并确保每一步都先保证完全正确再进入下一步：

1. `TaskSystemParallelSpawn`
2. `TaskSystemParallelThreadPoolSpinning`
3. `TaskSystemParallelThreadPoolSleeping`

#### Step 1：迈向并行任务系统（`TaskSystemParallelSpawn`）

在串行实现基础上扩展，使批量任务启动能够多线程并行执行：

- 构造函数参数 `num_threads` 规定了你的实现**最多可使用的工作线程数**（Maximum Number of Worker Threads）。
- 遵循“先做最简单方案”的工程原则，在每次调用 `run()` 时创建工作线程，并在 `run()` 返回前由主线程调用 `join()` 回收所有工作线程。这种方案实现简单且正确，但频繁创建与销毁线程会引入显著开销。
- 思考关键设计问题：如何将任务分配给工作线程？应当采用**静态分配（Static Assignment）**还是**动态分配（Dynamic Assignment）**？任务系统内部有哪些共享状态变量需要同步保护以防数据竞争？

#### Step 2：通过线程池消除频繁创建线程的开销（`TaskSystemParallelThreadPoolSpinning`）

Step 1 在每次 `run()` 调用中都会重新创建线程，当单任务计算代价很低时，线程创建开销将主导总耗时。因此本步改用**线程池（Thread Pool）**架构，提前一次性创建好全部工作线程（例如在构造函数中或首次调用 `run()` 时）。

- 作为初始线程池设计，让工作线程持续运行在一个 `while` 循环中不断检查是否有新任务待执行（这种忙等策略称为**自旋 / Spinning**）。工作线程如何判断当前存在可执行任务？
- 引入常驻线程池后，保障 `run()` 的同步返回语义不再像 `join()` 那样理所当然。如何准确判断本次批量启动中的所有任务都已执行完成？

#### Step 3：空闲时令线程休眠（`TaskSystemParallelThreadPoolSleeping`）

Step 2 的缺陷在于：当没有工作可做时，自旋等待的线程依然会霸占 CPU 核心的执行资源。无论是空闲工作线程自旋等待新批次到来，还是主线程自旋等待工作线程完成当前批次，都会浪费宝贵的 CPU 算力并干扰正在执行有效计算的线程。

本步要求通过**休眠（Sleeping）**机制进一步优化效率：

- 使用**条件变量（Condition Variables）**等同步原语，使等待中的工作线程（无任务时）与主线程（等待 `run()` 批次完成时）释放 CPU 核心进入内核休眠，直至被其他线程显式唤醒（`notify_one` / `notify_all`）。
- 本步涉及大量微妙的并发交错（Thread Interleavings）与潜在竞态条件（Race Conditions），必须严密推理每一种调度时序。
- **隐藏测试提醒**：官方在最终评判正确性时，除了 Starter Code 提供的性能测试集，还会运行一组未公开的额外工作负载，强烈建议自行构造极端并发边界测试。

---

## Part B：支持有向无环任务图执行（Supporting Execution of Task Graphs）

在 Part B 中，你需要在 `part_b/` 目录下扩展 Part A 的休眠线程池实现，使其支持**带显式依赖关系的异步批量任务启动**。`ITaskSystem` 为此定义了以下两个接口：

```cpp
virtual TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps) = 0;
virtual void sync() = 0;
```

### 异步任务启动（Asynchronous Task Launch）

与 `run()` 不同，通过 `runAsyncWithDeps()` 提交的批量任务与调用线程**异步（Asynchronously）**执行：`runAsyncWithDeps()` 应当**立即返回**给调用者（即使内部任务尚未开始或尚未完成），并返回一个唯一标识本次批量启动的 `TaskID`。

调用线程通过调用 `sync()` 来等待所有先前提交的任务完成。`sync()` 只有在**此前任意 `runXXX` 调用所创建的所有任务均已执行完毕**后，才能返回调用者。示例如下：

```cpp
// 假设 taskA 和 taskB 是合法的 IRunnable 实例...
std::vector<TaskID> noDeps;  // 空依赖向量

ITaskSystem *t = new TaskSystem(num_threads);

// 异步批量启动 4 个任务
TaskID launchA = t->runAsyncWithDeps(taskA, 4, noDeps);

// 异步批量启动 8 个任务
TaskID launchB = t->runAsyncWithDeps(taskB, 8, noDeps);

// 此刻 launchA 与 launchB 对应的任务可能仍在后台并发执行

t->sync();

// 此刻保证 launchA 与 launchB 共计 12 个任务已全部结束
```

准确来说，`runAsyncWithDeps()` 仅向运行时注册一次批量任务启动，运行时有权在下次 `sync()` 返回前的任意时刻调度这些任务；规范并不要求 `launchA` 的任务必须先于 `launchB` 启动。

### 显式依赖约束与任务图（Explicit Dependencies & Task Graph）

`runAsyncWithDeps()` 的第三个参数 `deps` 是一个 `TaskID` 向量，指向此前通过 `runAsyncWithDeps()` 启动的若干前置批次。**任务运行时必须确保 `deps` 中所有前置批次的全部任务彻底完成后，才允许启动当前批次中的任何单个任务。**示例如下：

```cpp
std::vector<TaskID> noDeps;  // 空向量
std::vector<TaskID> depOnA;
std::vector<TaskID> depOnBC;

ITaskSystem *t = new TaskSystem(num_threads);

TaskID launchA = t->runAsyncWithDeps(taskA, 128, noDeps);
depOnA.push_back(launchA);

TaskID launchB = t->runAsyncWithDeps(taskB, 2, depOnA);
TaskID launchC = t->runAsyncWithDeps(taskC, 6, depOnA);
depOnBC.push_back(launchB);
depOnBC.push_back(launchC);

TaskID launchD = t->runAsyncWithDeps(taskD, 32, depOnBC);
t->sync();
```

上述代码构成了一个典型的**有向无环任务图（DAG, Directed Acyclic Graph）**——每个节点代表一次批量任务启动，有向边 $X \to Y$ 表示 $Y$ 依赖于 $X$ 的输出结果（对应官方 `figs/task_graph.png`）：

```text
                 +---------------------------+
                 |  launchA (taskA: 128 个)  |
                 +---------------------------+
                      /                 \
                     v                   v
      +-----------------------+  +-----------------------+
      | launchB (taskB: 2 个) |  | launchC (taskC: 6 个) |
      +-----------------------+  +-----------------------+
                      \                 /
                       v               v
                 +---------------------------+
                 |  launchD (taskD: 32 个)   |
                 +---------------------------+
```

在上图中，`launchB`（2 个任务）与 `launchC`（6 个任务）都依赖 `launchA`（128 个任务），且 `launchD`（32 个任务）同时依赖 `launchB` 与 `launchC`。运行时可以任意顺序甚至**同时并行**执行 `launchB` 和 `launchC` 的任务。注意，在一台拥有 8 个硬件执行上下文的机器上，单独执行 `launchB`（2 个任务）或 `launchC`（6 个任务）都无法打满全部核心，而同时调度两者（$2 + 6 = 8$）则能充分利用整机算力。

### Part B 实现要求与官方提示（`part_b/`）

在 `part_b/` 目录中，你**只需**扩展实现 `TaskSystemParallelThreadPoolSleeping` 的 `runAsyncWithDeps()`、`sync()` 与 `run()`（无需在 Part B 中实现 `TaskSystemParallelSpawn` 或 `TaskSystemParallelThreadPoolSpinning`）。使用带 `Async` 后缀的测试套件（例如 `python3 ../tests/run_test_harness.py -a` 或小规模调试用例 `simple_test_async`）验证正确性与性能。

官方提供了 6 条关键架构提示：

1. **入队即返回**：可将 `runAsyncWithDeps()` 理解为向内部“工作队列”写入一条对应本次批量启动（或其中每个任务）的记录，写入完毕即可立刻返回调用者。
2. **依赖完成触发点**：Part B 的核心在于精确的依赖记账（Bookkeeping）——当某次批量启动中的所有任务全部执行完毕时，必须检查并解锁下游依赖它的新任务。
3. **双队列架构（Waiting + Ready）**：建议维护两类核心数据结构：（1）**等待队列 / 等待表（Waiting Structure）**，存放已通过 `runAsyncWithDeps()` 提交、但因前置依赖尚未完成而暂不可执行的任务；（2）**就绪队列（Ready Queue）**，存放所有前置依赖均已满足、工作线程随时可领取执行的任务。
4. **TaskID 不会溢出**：无需担心 32 位整数回绕（测试不会提交超过 $2^{31}$ 次批量启动）。
5. **调用模式隔离假设**：可以假定测试程序要么只调用 `run()`，要么只调用 `runAsyncWithDeps()` + `sync()`，不会混用需要 `run()` 隐式等待先前异步任务的场景。这意味着你可以在 Part B 中直接用 `runAsyncWithDeps(runnable, num_total_tasks, {})` 紧接 `sync()` 来实现 `run()`。
6. **单调用者线程假设**：可以假定测试程序不会另开多个外部应用线程并发调用你的 `ITaskSystem` 接口，所有多线程并发均源自你的任务系统内部工作线程与单一主调用线程。

---

## 评分标准与提交要求（Grading & Handin）

### 分值分配（总计 100 分）

| 评分模块 | 细分项 | 分值 | 性能达标阈值（相对官方参考实现） |
| :--- | :--- | :---: | :--- |
| **Part A（50 分）** | `TaskSystemParallelSpawn::run()` 正确性 5 分 + 性能 5 分 | 10 分 | $\le 1.20\times$（参考耗时 20% 以内） |
| **Part A（50 分）** | `TaskSystemParallelThreadPoolSpinning::run()` 正确性 10 分 + 性能 10 分 | 20 分 | $\le 1.20\times$（参考耗时 20% 以内） |
| **Part A（50 分）** | `TaskSystemParallelThreadPoolSleeping::run()` 正确性 10 分 + 性能 10 分 | 20 分 | $\le 1.20\times$（参考耗时 20% 以内） |
| **Part B（40 分）** | `TaskSystemParallelThreadPoolSleeping` 的 `runAsyncWithDeps()` / `run()` / `sync()` 正确性 | 30 分 | 仅考核 `Parallel + Thread Pool + Sleep` |
| **Part B（40 分）** | `TaskSystemParallelThreadPoolSleeping` 的异步任务图执行性能 | 10 分 | $\le 1.50\times$（参考耗时 50% 以内） |
| **Writeup（10 分）** | 实验设计分析报告（PDF） | 10 分 | — |

注意：**性能分仅在所有正确性检查全部通过后才予评定**，且官方评分脚本还会使用未公开的额外测试集验证正确性。

### 提交文件与 Writeup 问题清单

通过 Gradescope 提交代码压缩包（`tar -czvf asst2.tar.gz asst2_submission`）与实验报告 PDF，包含以下 5 个文件：

- `part_a/tasksys.cpp`
- `part_a/tasksys.h`
- `part_b/tasksys.cpp`
- `part_b/tasksys.h`
- Writeup PDF（需回答以下 3 个核心问题）：
  1. **任务系统架构说明（约 1 页）**：除整体工作原理外，重点回答：（a）如何管理线程（例如线程池设计）；（b）如何将任务分配给工作线程（静态分配还是动态分配）；（c）Part B 中如何追踪依赖关系以保证任务图按合法顺序正确执行。
  2. **简单实现反超复杂实现的现象分析**：在 Part A 中，更简单的实现（如完全串行或每次 `run()` 重新创建线程）有时表现与高级线程池相当甚至更优。请结合具体测试案例解释原因：在哪些场景下串行版本最快？为什么？在哪些场景下每次新建线程版本与线程池表现相当，又在哪些场景下严重落后？
  3. **自定义测试说明**：描述你为本实验新增的一个测试——它执行什么计算、旨在检验什么问题、如何验证你的实现在该测试中表现良好，以及该测试结果是否促使你改进了任务系统实现。

---

## 测试基准套件说明（`tests/README.md`）

测试框架 `run_test_harness.py` 共包含 11 组代表性基准测试（`tests/tests.h` 与 `tests/main.cpp` 中还定义了 `simple_test_sync`、`simple_test_async`、`simple_run_deps_test`、`strict_diamond_deps_async`、`strict_graph_deps_{small,med,large}_async` 等额外专项测试）：

| 测试名称 | 批量启动次数 | 每批任务数 | 核心工作负载与依赖特征 |
| :--- | :---: | :---: | :--- |
| **SuperSuperLight** | 400 | 64 | 分配两个大小为 $2^{15}$ 的缓冲区，每轮交替方向拷贝元素；单任务耗时极短，极端考验调度与同步开销 |
| **SuperLight** | 400 | 64 | 与 `SuperSuperLight` 相同缓冲区尺寸（$2^{15}$），但拷贝前先对输入元素自增；极轻计算负载 |
| **PingPongEqual** | 400 | 64 | 缓冲区扩大至 $2^{19}$ 元素，交替递增拷贝，且各任务计算量完全均衡 |
| **PingPongUnequal** | 400 | 64 | 与 `PingPongEqual` 结构相同，但不同任务分得的工作量不均，直接检验动态负载均衡能力 |
| **RecursiveFibonacci** | 30 | 256 | 使用极度计算密集的递归算法计算斐波那契数 |
| **MathOperationsInTightForLoop** | 2000 | 16 | 无输入，每个任务执行 32 次密集数学运算（指数、对数、乘、加）并写入大小 512 的输出数组；异步版中每批次依赖前一批次（长串行链） |
| **MathOperationsInTightForLoopFewerTasks** | 2000 | 9 | 与上项总计算量相同（512 份工作），但仅拆分为 9 个任务（少于 16 核且负载略有不均） |
| **MathOperationsInTightForLoopFanIn** | 256 + 1 | 64（计算） | 扇入（Fan-In）结构：256 批独立密集数学任务（每批 64 任务写 2048 数组），最后接 1 批依赖全部 256 批的向量求和归约（输入 $256\times 2048 \to$ 输出 $2048$） |
| **MathOperationsInTightForLoopReductionTree** | 32 + 树节点 | 64（计算） | 二叉归约树结构：32 批密集数学任务（每批写 16384 数组），后续以二叉树层级逐对做向量加归约（每次归约输入 $32768 \to$ 输出 $16384$，依赖两个前驱） |
| **SpinBetweenRunCalls** | 3 | 1, 2, 1 | 第 1 批：1 个极轻拷贝任务；第 2 批：2 个中等重量递归计算 $\text{Fib}(40)$ 任务；第 3 批：1 个极轻任务（异步版中第 3 批依赖前两批）。专门暴露空闲线程自旋争抢 CPU 的性能损失 |
| **MandelbrotChunked** | 1 | 128 | 单次批量启动 128 个任务计算 Mandelbrot 分形图（连续行块划分）。计算密集且仅启动 1 次，因此 `AlwaysSpawn` 与线程池性能应非常接近 |

---

## C++ 并发同步入门教程（`tutorial/README.md` 与 `tutorial/tutorial.cpp`）

本实验需要创建 C++ 线程，并使用互斥锁（Mutex）、条件变量（Condition Variable）以及原子操作（Atomics）等同步原语。

### 1. 创建 C++ 线程（`std::thread`）

构造 `std::thread` 对象即可启动新线程，并在主线程调用 `join()` 等待子线程执行完毕：

```cpp
#include <thread>
#include <stdio.h>

void my_func(int thread_id, int num_threads) {
    printf("Hello from spawned thread %d of %d\n", thread_id, num_threads);
}

int main(int argc, char** argv) {
    std::thread t0 = std::thread(my_func, 0, 2);
    std::thread t1 = std::thread(my_func, 1, 2);

    printf("The main thread is running concurrently with spawned threads.\n");

    t0.join();
    t1.join();

    printf("Spawned threads have terminated at this point.\n");
    return 0;
}
```

### 2. 互斥锁（`std::mutex`）

C++ 标准库提供 `std::mutex`（Mutual Exclusion 的缩写）来防止多线程同时访问共享数据：调用 `mutex::lock()` 会阻塞直至获得锁，`mutex::unlock()` 释放锁。

为了避免忘记解锁或异常退出导致死锁，C++ 提供 RAII 锁封装类 `std::lock_guard`（构造加锁、离开作用域自动解锁）与 `std::unique_lock`（支持灵活手动解锁与条件变量配合）。`tutorial/tutorial.cpp` 中的 `mutex_example()` 演示了如何使用互斥锁保证共享计数器“读-改-写”操作的原子性。

### 3. 条件变量（`std::condition_variable`）

条件变量维护一组等待特定事件/条件成立的线程队列，并与互斥锁配合实现高效的跨线程通知。核心操作包括：

- **`wait(unique_lock)`**：调用线程必须先持有与条件变量关联的互斥锁；进入 `wait()` 时系统原子地释放该锁并使线程休眠；当收到通知被唤醒后，`wait()` 会在返回前重新获取该互斥锁，以便线程安全地检查共享状态谓词。
- **`notify_one()` / `notify_all()`**：分别唤醒一个或全部正在该条件变量上等待的线程。例如在任务执行系统中，当所有工作线程都在休眠等待新批次时，应用调用 `run()` 后即可通过 `notify_all()` 唤醒所有工作线程投入执行。

### 4. C++ 原子类型（`std::atomic<T>`）

对于简单的共享计数器，C++ 提供无锁硬件原子抽象 `std::atomic<T>`：

```cpp
std::atomic<int> my_counter;
```

此时 `my_counter++` 等操作由底层原子指令保障其原子性，无需外层加锁。

### 官方同步教程源码：`tutorial/tutorial.cpp`

```cpp
#include <condition_variable>
#include <mutex>
#include <thread>

#include <stdio.h>

/*
 Wrapper class around an integer counter and a mutex.
 */
class Counter {
    public:
        int counter_;
        std::mutex* mutex_;
        Counter() {
            counter_ = 0;
            mutex_ = new std::mutex();
        }
        ~Counter() {
            delete mutex_;
        }
};

void increment_counter_fn(Counter* counter) {
    for (int i = 0; i < 10000; i++) {
        // Call lock() method to acquire lock.
        counter->mutex_->lock();
        // Since multiple threads are trying to perform an increment, the
        // increment needs to be protected by a mutex.
        counter->counter_++;
        // Call unlock() method to release lock.
        counter->mutex_->unlock();
    }
}

/*
 * Threads increment a shared counter in a tight for loop 10,000 times.
 */
void mutex_example() {
    int num_threads = 8;

    printf("==============================================================\n");
    printf("Starting %d threads to increment counter...\n", num_threads);
    std::thread* threads = new std::thread[num_threads];
    Counter* counter = new Counter();
    // `num_threads` threads will call `increment_counter_fn`, trying to
    // increment `counter`.
    for (int i = 0; i < num_threads; i++) {
        threads[i] = std::thread(increment_counter_fn, counter);
    }
    // Wait for spawned threads to complete.
    for (int i = 0; i < num_threads; i++) {
        threads[i].join();
    }
    // Verify that final counter value is (10000 * `num_threads`).
    printf("Final counter value: %d...\n", counter->counter_);
    printf("==============================================================\n");

    delete counter;
    delete[] threads;
}

/*
 * Wrapper class around a counter, a condition variable, and a mutex.
 */
class ThreadState {
    public:
        std::condition_variable* condition_variable_;
        std::mutex* mutex_;
        int counter_;
        int num_waiting_threads_;
        ThreadState(int num_waiting_threads) {
            condition_variable_ = new std::condition_variable();
            mutex_ = new std::mutex();
            counter_ = 0;
            num_waiting_threads_ = num_waiting_threads;
        }
        ~ThreadState() {
            delete condition_variable_;
            delete mutex_;
        }
};

void signal_fn(ThreadState* thread_state) {
    // Acquire mutex to make sure the shared counter is read in a
    // consistent state.
    thread_state->mutex_->lock();
    while (thread_state->counter_ < thread_state->num_waiting_threads_) {
        thread_state->mutex_->unlock();
        // Release the mutex before calling `notify_all()` to make sure
        // waiting threads have a chance to make progress.
        thread_state->condition_variable_->notify_all();
        // Re-acquire the mutex to read the shared counter again.
        thread_state->mutex_->lock();
    }
    thread_state->mutex_->unlock();
}

void wait_fn(ThreadState* thread_state) {
    // A lock must be held in order to wait on a condition variable.
    // This lock is atomically released before the thread goes to sleep
    // when `wait()` is called. The lock is atomically re-acquired when
    // the thread is woken up using `notify_all()`.
    std::unique_lock<std::mutex> lk(*thread_state->mutex_);
    thread_state->condition_variable_->wait(lk);
    // Increment the shared counter with the lock re-acquired to inform the
    // signaling thread that this waiting thread has successfully been
    // woken up.
    thread_state->counter_++;
    printf("Lock re-acquired after wait()...\n");
    lk.unlock();
}

/*
 * Signaling thread spins until each waiting thread increments a shared
 * counter after being woken up from the `wait()` method.
 */
void condition_variable_example() {
    int num_threads = 3;

    printf("==============================================================\n");
    printf("Starting %d threads for signal-and-waiting...\n", num_threads);
    std::thread* threads = new std::thread[num_threads];
    ThreadState* thread_state = new ThreadState(num_threads-1);
    threads[0] = std::thread(signal_fn, thread_state);
    for (int i = 1; i < num_threads; i++) {
        threads[i] = std::thread(wait_fn, thread_state);
    }
    for (int i = 0; i < num_threads; i++) {
        threads[i].join();
    }
    printf("==============================================================\n");

    delete thread_state;
    delete[] threads;
}


int main(int argc, char** argv) {
   mutex_example();
   condition_variable_example();
}
```

---

## 官方完整 Starter Code 与测试框架源码

以下原样保留 Assignment 2 仓库中的全部核心头文件、Part A/B 启动骨架、公共工具与测试驱动源码。

### `part_a/itasksys.h`（与 `part_b/itasksys.h` 完全一致）

```cpp
#ifndef _ITASKSYS_H
#define _ITASKSYS_H
#include <vector>

typedef int TaskID;

class IRunnable {
    public:
        virtual ~IRunnable();

        /*
          Executes an instance of the task as part of a bulk task launch.
          
           - task_id: the current task identifier. This value will be
              between 0 and num_total_tasks-1.
              
           - num_total_tasks: the total number of tasks in the bulk
             task launch.
         */
        virtual void runTask(int task_id, int num_total_tasks) = 0;
};

class ITaskSystem {
    public:
        /*
          Instantiates a task system.

           - num_threads: the maximum number of threads that the task system
             can use.
         */
        ITaskSystem(int num_threads);
        virtual ~ITaskSystem();
        virtual const char* name() = 0;

        /*
          Executes a bulk task launch of num_total_tasks.  Task
          execution is synchronous with the calling thread, so run()
          will return only when the execution of all tasks is
          complete.
        */
        virtual void run(IRunnable* runnable, int num_total_tasks) = 0;

        /*
          Executes an asynchronous bulk task launch of
          num_total_tasks, but with a dependency on prior launched
          tasks.


          The task runtime must complete execution of the tasks
          associated with all bulk task launches referenced in the
          array `deps` before beginning execution of *any* task in
          this bulk task launch.

          The caller must invoke sync() to guarantee completion of the
          tasks in this bulk task launch.
 
          Returns an identifer that can be used in subsequent calls to
          runAsnycWithDeps() to specify a dependency of some future
          bulk task launch on this bulk task launch.
         */
        virtual TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                        const std::vector<TaskID>& deps) = 0;

        /*
          Blocks until all tasks created as a result of **any prior**
          runXXX calls are done.
         */
        virtual void sync() = 0;
};
#endif
```

### `part_a/tasksys.h`（与 `part_b/tasksys.h` 初始骨架一致）

```cpp
#ifndef _TASKSYS_H
#define _TASKSYS_H

#include "itasksys.h"

/*
 * TaskSystemSerial: This class is the student's implementation of a
 * serial task execution engine.  See definition of ITaskSystem in
 * itasksys.h for documentation of the ITaskSystem interface.
 */
class TaskSystemSerial: public ITaskSystem {
    public:
        TaskSystemSerial(int num_threads);
        ~TaskSystemSerial();
        const char* name();
        void run(IRunnable* runnable, int num_total_tasks);
        TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps);
        void sync();
};

/*
 * TaskSystemParallelSpawn: This class is the student's implementation of a
 * parallel task execution engine that spawns threads in every run()
 * call.  See definition of ITaskSystem in itasksys.h for documentation
 * of the ITaskSystem interface.
 */
class TaskSystemParallelSpawn: public ITaskSystem {
    public:
        TaskSystemParallelSpawn(int num_threads);
        ~TaskSystemParallelSpawn();
        const char* name();
        void run(IRunnable* runnable, int num_total_tasks);
        TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps);
        void sync();
};

/*
 * TaskSystemParallelThreadPoolSpinning: This class is the student's
 * implementation of a parallel task execution engine that uses a
 * thread pool. See definition of ITaskSystem in itasksys.h for
 * documentation of the ITaskSystem interface.
 */
class TaskSystemParallelThreadPoolSpinning: public ITaskSystem {
    public:
        TaskSystemParallelThreadPoolSpinning(int num_threads);
        ~TaskSystemParallelThreadPoolSpinning();
        const char* name();
        void run(IRunnable* runnable, int num_total_tasks);
        TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps);
        void sync();
};

/*
 * TaskSystemParallelThreadPoolSleeping: This class is the student's
 * optimized implementation of a parallel task execution engine that uses
 * a thread pool. See definition of ITaskSystem in
 * itasksys.h for documentation of the ITaskSystem interface.
 */
class TaskSystemParallelThreadPoolSleeping: public ITaskSystem {
    public:
        TaskSystemParallelThreadPoolSleeping(int num_threads);
        ~TaskSystemParallelThreadPoolSleeping();
        const char* name();
        void run(IRunnable* runnable, int num_total_tasks);
        TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps);
        void sync();
};

#endif
```

### `part_a/tasksys.cpp`

```cpp
#include "tasksys.h"


IRunnable::~IRunnable() {}

ITaskSystem::ITaskSystem(int num_threads) {}
ITaskSystem::~ITaskSystem() {}

/*
 * ================================================================
 * Serial task system implementation
 * ================================================================
 */

const char* TaskSystemSerial::name() {
    return "Serial";
}

TaskSystemSerial::TaskSystemSerial(int num_threads): ITaskSystem(num_threads) {
}

TaskSystemSerial::~TaskSystemSerial() {}

void TaskSystemSerial::run(IRunnable* runnable, int num_total_tasks) {
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemSerial::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                          const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemSerial::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelSpawn::name() {
    return "Parallel + Always Spawn";
}

TaskSystemParallelSpawn::TaskSystemParallelSpawn(int num_threads): ITaskSystem(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
}

TaskSystemParallelSpawn::~TaskSystemParallelSpawn() {}

void TaskSystemParallelSpawn::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Part A.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelSpawn::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                 const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemParallelSpawn::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Thread Pool Spinning Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelThreadPoolSpinning::name() {
    return "Parallel + Thread Pool + Spin";
}

TaskSystemParallelThreadPoolSpinning::TaskSystemParallelThreadPoolSpinning(int num_threads): ITaskSystem(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
}

TaskSystemParallelThreadPoolSpinning::~TaskSystemParallelThreadPoolSpinning() {}

void TaskSystemParallelThreadPoolSpinning::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Part A.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelThreadPoolSpinning::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                              const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemParallelThreadPoolSpinning::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Thread Pool Sleeping Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelThreadPoolSleeping::name() {
    return "Parallel + Thread Pool + Sleep";
}

TaskSystemParallelThreadPoolSleeping::TaskSystemParallelThreadPoolSleeping(int num_threads): ITaskSystem(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
}

TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() {
    //
    // TODO: CS149 student implementations may decide to perform cleanup
    // operations (such as thread pool shutdown construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
}

void TaskSystemParallelThreadPoolSleeping::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Parts A and B.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                    const std::vector<TaskID>& deps) {


    //
    // TODO: CS149 students will implement this method in Part B.
    //

    return 0;
}

void TaskSystemParallelThreadPoolSleeping::sync() {

    //
    // TODO: CS149 students will modify the implementation of this method in Part B.
    //

    return;
}
```

### `part_b/tasksys.cpp`

```cpp
#include "tasksys.h"


IRunnable::~IRunnable() {}

ITaskSystem::ITaskSystem(int num_threads) {}
ITaskSystem::~ITaskSystem() {}

/*
 * ================================================================
 * Serial task system implementation
 * ================================================================
 */

const char* TaskSystemSerial::name() {
    return "Serial";
}

TaskSystemSerial::TaskSystemSerial(int num_threads): ITaskSystem(num_threads) {
}

TaskSystemSerial::~TaskSystemSerial() {}

void TaskSystemSerial::run(IRunnable* runnable, int num_total_tasks) {
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemSerial::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                          const std::vector<TaskID>& deps) {
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemSerial::sync() {
    return;
}

/*
 * ================================================================
 * Parallel Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelSpawn::name() {
    return "Parallel + Always Spawn";
}

TaskSystemParallelSpawn::TaskSystemParallelSpawn(int num_threads): ITaskSystem(num_threads) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
}

TaskSystemParallelSpawn::~TaskSystemParallelSpawn() {}

void TaskSystemParallelSpawn::run(IRunnable* runnable, int num_total_tasks) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelSpawn::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                 const std::vector<TaskID>& deps) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemParallelSpawn::sync() {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
    return;
}

/*
 * ================================================================
 * Parallel Thread Pool Spinning Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelThreadPoolSpinning::name() {
    return "Parallel + Thread Pool + Spin";
}

TaskSystemParallelThreadPoolSpinning::TaskSystemParallelThreadPoolSpinning(int num_threads): ITaskSystem(num_threads) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
}

TaskSystemParallelThreadPoolSpinning::~TaskSystemParallelThreadPoolSpinning() {}

void TaskSystemParallelThreadPoolSpinning::run(IRunnable* runnable, int num_total_tasks) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelThreadPoolSpinning::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                              const std::vector<TaskID>& deps) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemParallelThreadPoolSpinning::sync() {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
    return;
}

/*
 * ================================================================
 * Parallel Thread Pool Sleeping Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelThreadPoolSleeping::name() {
    return "Parallel + Thread Pool + Sleep";
}

TaskSystemParallelThreadPoolSleeping::TaskSystemParallelThreadPoolSleeping(int num_threads): ITaskSystem(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
}

TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() {
    //
    // TODO: CS149 student implementations may decide to perform cleanup
    // operations (such as thread pool shutdown construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
}

void TaskSystemParallelThreadPoolSleeping::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Parts A and B.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                    const std::vector<TaskID>& deps) {


    //
    // TODO: CS149 students will implement this method in Part B.
    //

    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemParallelThreadPoolSleeping::sync() {

    //
    // TODO: CS149 students will modify the implementation of this method in Part B.
    //

    return;
}
```

### 公共工具源码：`common/CycleTimer.h` 与 `common/ppm.cpp`

```cpp
// common/CycleTimer.h
#ifndef SYRAH_CYCLE_TIMER_H_
#define SYRAH_CYCLE_TIMER_H_

#include <chrono>
#include <cstdint>

class CycleTimer {
 public:
  using SysClock = std::uint64_t;
  using Clock = std::chrono::steady_clock;
  using Seconds = std::chrono::duration<double>;

  // Returns seconds elapsed since the first call, using a monotonic clock.
  // Thread-safe since C++11 (static local initialization is thread-safe).
  static inline double currentSeconds() {
    static const Clock::time_point t0 = Clock::now();
    return Seconds{Clock::now() - t0}.count();
  }

  // Utility class: no instances.
  CycleTimer() = delete;
  ~CycleTimer() = delete;
  CycleTimer(const CycleTimer&) = delete;
  CycleTimer& operator=(const CycleTimer&) = delete;
};

#endif  // SYRAH_CYCLE_TIMER_H_
```

```cpp
// common/ppm.cpp
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <algorithm>



void
writePPMImage(int* data, int width, int height, const char *filename, int maxIterations)
{
    FILE *fp = fopen(filename, "wb");

    // write ppm header
    fprintf(fp, "P6\n");
    fprintf(fp, "%d %d\n", width, height);
    fprintf(fp, "255\n");

    for (int i = 0; i < width*height; ++i) {

        // Clamp iteration count for this pixel, then scale the value
        // to 0-1 range.  Raise resulting value to a power (<1) to
        // increase brightness of low iteration count
        // pixels. a.k.a. Make things look cooler.

        float mapped = pow( std::min(static_cast<float>(maxIterations),
                                     static_cast<float>(data[i])) / 256.f, .5f);

        // convert back into 0-255 range, 8-bit channels
        unsigned char result = static_cast<unsigned char>(255.f * mapped);
        for (int j = 0; j < 3; ++j)
            fputc(result, fp);
    }
    fclose(fp);
    printf("Wrote image file %s\n", filename);
}
```

### 测试驱动源码：`tests/main.cpp`、`tests/main_ref.cpp` 与 `tests/run_test_harness.py`

```cpp
// tests/main.cpp
#include <stdlib.h>
#include <stdio.h>
#include <getopt.h>
#include <string>
#include <assert.h>

#include "tasksys.h"
#include "tests.h"

#define DEFAULT_NUM_THREADS 8
#define DEFAULT_NUM_TIMING_ITERATIONS 3


void usage(const char* progname, std::string *testnames, int num_tests) {
    printf("Usage: %s [options] testname\n", progname);
    printf("Program Options:\n");
    printf("  -n  --num_threads  <INT>      Number of threads: <INT> (default=%d)\n", DEFAULT_NUM_THREADS);
    printf("  -i  --num_timing_iterations <INT> Number of timing iterations: <INT> (default=%d)\n", DEFAULT_NUM_TIMING_ITERATIONS);
    printf("  -?  --help                    This message\n");
    printf("Valid testnames are:");
    for(int i = 0; i < num_tests; i++) {
        printf(" %s%c", testnames[i].c_str(), (char)((i+1 == num_tests) ? '\n' : ','));
    }
}

enum TaskSystemType {
    SERIAL,
    PARALLEL_SPAWN,
    PARALLEL_THREAD_POOL_SPINNING,
    PARALLEL_THREAD_POOL_SLEEPING,
    N_TASKSYS_IMPLS, // This must be in the last position.
};

ITaskSystem *selectTaskSystemRefImpl(int num_threads, TaskSystemType type) {
    assert(type < N_TASKSYS_IMPLS);

    if (type == SERIAL) {
        return new TaskSystemSerial(num_threads);
    } else if (type == PARALLEL_SPAWN) {
        return new TaskSystemParallelSpawn(num_threads);
    } else if (type == PARALLEL_THREAD_POOL_SPINNING) {
        return new TaskSystemParallelThreadPoolSpinning(num_threads);
    } else if (type == PARALLEL_THREAD_POOL_SLEEPING) {
        return new TaskSystemParallelThreadPoolSleeping(num_threads);
    } else {
        return NULL;
    }
}

int main(int argc, char** argv)
{
    const int n_tests = 31;
    int num_threads = DEFAULT_NUM_THREADS;
    int num_timing_iterations = DEFAULT_NUM_TIMING_ITERATIONS;

    TestResults (*test[n_tests])(ITaskSystem*) = {
        simpleTestSync,
        simpleTestAsync,
        pingPongEqualTest,
        pingPongUnequalTest,
        superLightTest,
        superSuperLightTest,
        recursiveFibonacciTest,
        mathOperationsInTightForLoopTest,
        mathOperationsInTightForLoopFewerTasksTest,
        mathOperationsInTightForLoopFanInTest,
        mathOperationsInTightForLoopReductionTreeTest,
        spinBetweenRunCallsTest,
        mandelbrotChunkedTest,
        pingPongEqualAsyncTest,
        pingPongUnequalAsyncTest,
        superLightAsyncTest,
        superSuperLightAsyncTest,
        recursiveFibonacciAsyncTest,
        mathOperationsInTightForLoopAsyncTest,
        mathOperationsInTightForLoopFewerTasksAsyncTest,
        mathOperationsInTightForLoopFanInAsyncTest,
        mathOperationsInTightForLoopReductionTreeAsyncTest,
        mandelbrotChunkedAsyncTest,
        spinBetweenRunCallsAsyncTest,
        simpleRunDepsTest,
        strictDiamondDepsTest,
        strictGraphDepsSmall,
        strictGraphDepsMedium,
        strictGraphDepsLarge,
    };

    std::string test_names[n_tests] = {
        "simple_test_sync",
        "simple_test_async",
        "ping_pong_equal",
        "ping_pong_unequal",
        "super_light",
        "super_super_light",
        "recursive_fibonacci",
        "math_operations_in_tight_for_loop",
        "math_operations_in_tight_for_loop_fewer_tasks",
        "math_operations_in_tight_for_loop_fan_in",
        "math_operations_in_tight_for_loop_reduction_tree",
        "spin_between_run_calls",
        "mandelbrot_chunked",
        "ping_pong_equal_async",
        "ping_pong_unequal_async",
        "super_light_async",
        "super_super_light_async",
        "recursive_fibonacci_async",
        "math_operations_in_tight_for_loop_async",
        "math_operations_in_tight_for_loop_fewer_tasks_async",
        "math_operations_in_tight_for_loop_fan_in_async",
        "math_operations_in_tight_for_loop_reduction_tree_async",
        "mandelbrot_chunked_async",
        "spin_between_run_calls_async",
        "simple_run_deps_test",
        "strict_diamond_deps_async",
        "strict_graph_deps_small_async",
        "strict_graph_deps_med_async",
        "strict_graph_deps_large_async",
    };
 
    // Parse commandline options
    int opt;
    static struct option long_options[] = {
        {"num_threads",           1, 0,  'n'},
        {"num_timing_iterations", 1, 0,  'i'},
        {"help",                  0, 0,  '?'},
    };

    while ((opt = getopt_long(argc, argv, "n:i:?", long_options, NULL)) != EOF) {

        switch (opt) {
        case 'n':
            num_threads = atoi(optarg);
            break;
        case 'i':
            num_timing_iterations = atoi(optarg);
            break;
        case '?':
        default:
            usage(argv[0], test_names, n_tests);
            return 1;
        }
    }

    if (optind + 1 > argc) {
        fprintf(stderr, "Error: missing test_name!\n");
        usage(argv[0], test_names, n_tests);
        return 1;
    }

    std::string test_name = argv[optind];

    bool found = false;
    for (int test_id = 0; test_id < n_tests; test_id++) {
        if (test_names[test_id].compare(test_name) != 0) {
            continue;
        }

        found = true;
        printf("============================================================="
               "======================\n");
        printf("Test name: %s\n", test_names[test_id].c_str());
        printf("============================================================="
               "======================\n");

        for (int i = 0; i < N_TASKSYS_IMPLS; i++) {
            double minT = 1e30;
            for (int j = 0; j < num_timing_iterations; j++) {

                // Create a new task system
                ITaskSystem *t = selectTaskSystemRefImpl(num_threads, (TaskSystemType) i);

                // Run test
                TestResults result = test[test_id](t);

                // Check that the test result was correct
                if (!result.passed) {
                    printf("ERROR: Results did not pass correctness check! (iter=%d, ref_impl=%s)\n",
                        j, t->name());
                    exit(1);
                }

                minT = std::min(minT, result.time);

                // TODO: do this better
                if( j+1 == num_timing_iterations) {
                    printf("[%s]:\t\t[%.3f] ms\n", t->name(), minT * 1000);
                }

                // Shutdown task system so each timing run is from a clean start
                delete t;
            }
        }
        printf("============================================================="
               "======================\n");
    }
    if (!found) {
        fprintf(stderr, "Error: invalid test_name!\n");
        usage(argv[0], test_names, n_tests);
        return 1;
    }

    return 0;
}
```

```cpp
// tests/main_ref.cpp
#include <stdlib.h>
#include <stdio.h>
#include <getopt.h>
#include <string>
#include <assert.h>

#include "tasksys_ref.h"
#include "tests.h"

#define DEFAULT_NUM_THREADS 8
#define DEFAULT_NUM_TIMING_ITERATIONS 3


void usage(const char* progname, std::string *testnames, int num_tests) {
    printf("Usage: %s [options] testname\n", progname);
    printf("Program Options:\n");
    printf("  -n  --num_threads  <INT>      Number of threads: <INT> (default=%d)\n", DEFAULT_NUM_THREADS);
    printf("  -i  --num_timing_iterations <INT> Number of timing iterations: <INT> (default=%d)\n", DEFAULT_NUM_TIMING_ITERATIONS);
    printf("  -?  --help                    This message\n");
    printf("Valid testnames are:");
    for(int i = 0; i < num_tests; i++) {
        printf(" %s%c", testnames[i].c_str(), (char)((i+1 == num_tests) ? '\n' : ','));
    }
}

enum TaskSystemType {
    SERIAL,
    PARALLEL_SPAWN,
    PARALLEL_THREAD_POOL_SPINNING,
    PARALLEL_THREAD_POOL_SLEEPING,
    N_TASKSYS_IMPLS, // This must be in the last position.
};

ITaskSystem *selectTaskSystemRefImpl(int num_threads, TaskSystemType type) {
    assert(type < N_TASKSYS_IMPLS);

    if (type == SERIAL) {
        return new TaskSystemSerial(num_threads);
    } else if (type == PARALLEL_SPAWN) {
        return new TaskSystemParallelSpawn(num_threads);
    } else if (type == PARALLEL_THREAD_POOL_SPINNING) {
        return new TaskSystemParallelThreadPool(num_threads, true, true);
    } else if (type == PARALLEL_THREAD_POOL_SLEEPING) {
        return new TaskSystemParallelThreadPool(num_threads, false, false);
    } else {
        return NULL;
    }
}

int main(int argc, char** argv)
{
    const int n_tests = 29;
    int num_threads = DEFAULT_NUM_THREADS;
    int num_timing_iterations = DEFAULT_NUM_TIMING_ITERATIONS;

    TestResults (*test[n_tests])(ITaskSystem*) = {
        pingPongEqualTest,
        pingPongUnequalTest,
        superLightTest,
        superSuperLightTest,
        recursiveFibonacciTest,
        mathOperationsInTightForLoopTest,
        mathOperationsInTightForLoopFewerTasksTest,
        mathOperationsInTightForLoopFanInTest,
        mathOperationsInTightForLoopReductionTreeTest,
        spinBetweenRunCallsTest,
        mandelbrotChunkedTest,
        pingPongEqualAsyncTest,
        pingPongUnequalAsyncTest,
        superLightAsyncTest,
        superSuperLightAsyncTest,
        recursiveFibonacciAsyncTest,
        mathOperationsInTightForLoopAsyncTest,
        mathOperationsInTightForLoopFewerTasksAsyncTest,
        mathOperationsInTightForLoopFanInAsyncTest,
        mathOperationsInTightForLoopReductionTreeAsyncTest,
        mandelbrotChunkedAsyncTest,
        spinBetweenRunCallsAsyncTest,
        simpleRunDepsTest,
        strictDiamondDepsTest,
        strictGraphDepsSmall,
        strictGraphDepsMedium,
        strictGraphDepsLarge,
    };

    std::string test_names[n_tests] = {
        "ping_pong_equal",
        "ping_pong_unequal",
        "super_light",
        "super_super_light",
        "recursive_fibonacci",
        "math_operations_in_tight_for_loop",
        "math_operations_in_tight_for_loop_fewer_tasks",
        "math_operations_in_tight_for_loop_fan_in",
        "math_operations_in_tight_for_loop_reduction_tree",
        "spin_between_run_calls",
        "mandelbrot_chunked",
        "ping_pong_equal_async",
        "ping_pong_unequal_async",
        "super_light_async",
        "super_super_light_async",
        "recursive_fibonacci_async",
        "math_operations_in_tight_for_loop_async",
        "math_operations_in_tight_for_loop_fewer_tasks_async",
        "math_operations_in_tight_for_loop_fan_in_async",
        "math_operations_in_tight_for_loop_reduction_tree_async",
        "mandelbrot_chunked_async",
        "spin_between_run_calls_async",
        "simple_run_deps_test",
        "strict_diamond_deps_async",
        "strict_graph_deps_small_async",
        "strict_graph_deps_med_async",
        "strict_graph_deps_large_async",
    };
 
    // Parse commandline options
    int opt;
    static struct option long_options[] = {
        {"num_threads",           1, 0,  'n'},
        {"num_timing_iterations", 1, 0,  'i'},
        {"help",                  0, 0,  '?'},
    };

    while ((opt = getopt_long(argc, argv, "n:i:?", long_options, NULL)) != EOF) {

        switch (opt) {
        case 'n':
            num_threads = atoi(optarg);
            break;
        case 'i':
            num_timing_iterations = atoi(optarg);
            break;
        case '?':
        default:
            usage(argv[0], test_names, n_tests);
            return 1;
        }
    }

    if (optind + 1 > argc) {
        fprintf(stderr, "Error: missing test_name!\n");
        usage(argv[0], test_names, n_tests);
        return 1;
    }

    std::string test_name = argv[optind];

    bool found = false;
    for (int test_id = 0; test_id < n_tests; test_id++) {
        if (test_names[test_id].compare(test_name) != 0) {
            continue;
        }

        found = true;
        printf("============================================================="
               "======================\n");
        printf("Test name: %s\n", test_names[test_id].c_str());
        printf("============================================================="
               "======================\n");

        for (int i = 0; i < N_TASKSYS_IMPLS; i++) {
            double minT = 1e30;
            for (int j = 0; j < num_timing_iterations; j++) {

                // Create a new task system
                ITaskSystem *t = selectTaskSystemRefImpl(num_threads, (TaskSystemType) i);

                // Run test
                TestResults result = test[test_id](t);

                // Check that the test result was correct
                if (!result.passed) {
                    printf("ERROR: Results did not pass correctness check! (iter=%d, ref_impl=%s)\n",
                        j, t->name());
                    exit(1);
                }

                minT = std::min(minT, result.time);

                // TODO: do this better
                if( j+1 == num_timing_iterations) {
                    printf("[%s]:\t\t[%.3f] ms\n", t->name(), minT * 1000);
                }

                // Shutdown task system so each timing run is from a clean start
                delete t;
            }
        }
        printf("============================================================="
               "======================\n");
    }
    if (!found) {
        fprintf(stderr, "Error: invalid test_name!\n");
        usage(argv[0], test_names, n_tests);
        return 1;
    }

    return 0;
}
```

```python
# tests/run_test_harness.py
import argparse
import platform
import re
import subprocess
import multiprocessing

STUDENT_BINARY_NAME = "runtasks"

if platform.system() == 'Darwin':
    if platform.machine() == "arm64":
        REFERENCE_BINARY_NAME = "runtasks_ref_osx_arm"
    else:
        REFERENCE_BINARY_NAME = "runtasks_ref_osx_x86"
else:
    if platform.machine() == "arm64":
        REFERENCE_BINARY_NAME = "runtasks_ref_linux_arm"
    else:
        REFERENCE_BINARY_NAME = "runtasks_ref_linux"

REFERENCE_BINARY_NAME = "runtasks_ref"
print(REFERENCE_BINARY_NAME)
print(platform.system(), platform.machine())
TASKSYS_DEFAULT_NUM_THREADS = multiprocessing.cpu_count()
UNSPECIFIED_NUM_THREADS = -1

PERF_THRESHOLD = 1.2
NUM_TEST_RUNS = 5

LIST_OF_TESTS = [
    ("super_super_light", UNSPECIFIED_NUM_THREADS),
    ("super_light", UNSPECIFIED_NUM_THREADS),
    ("ping_pong_equal", UNSPECIFIED_NUM_THREADS),
    ("ping_pong_unequal", UNSPECIFIED_NUM_THREADS),
    ("recursive_fibonacci", UNSPECIFIED_NUM_THREADS),
    ("math_operations_in_tight_for_loop", UNSPECIFIED_NUM_THREADS),
    ("math_operations_in_tight_for_loop_fewer_tasks", UNSPECIFIED_NUM_THREADS),
    ("math_operations_in_tight_for_loop_fan_in", UNSPECIFIED_NUM_THREADS),
    ("math_operations_in_tight_for_loop_reduction_tree", UNSPECIFIED_NUM_THREADS),
    ("spin_between_run_calls", UNSPECIFIED_NUM_THREADS),
    ("mandelbrot_chunked", UNSPECIFIED_NUM_THREADS),
]

LIST_OF_IMPLEMENTATIONS_ORIG = [
    "REFERENCE [Serial]",
    "REFERENCE [Parallel + Always Spawn]",
    "REFERENCE [Parallel + Thread Pool + Spin]",
    "REFERENCE [Parallel + Thread Pool + Sleep]",
    "STUDENT [Serial]",
    "STUDENT [Parallel + Always Spawn]",
    "STUDENT [Parallel + Thread Pool + Spin]",
    "STUDENT [Parallel + Thread Pool + Sleep]",
]

AUTHORS = ["STUDENT", "REFERENCE"]

LIST_OF_IMPLEMENTATIONS = [
    "[Serial]",
    "[Parallel + Always Spawn]",
    "[Parallel + Thread Pool + Spin]",
    "[Parallel + Thread Pool + Sleep]",
]


def run_test(cmd, is_reference):
    runtimes = {}
    try:
        output = subprocess.check_output(cmd, shell=True).decode('utf-8')
        for line in output.split('\n'):
            m = re.match(r'\[(.*)\]:\s+\[(\d+\.\d+)\] ms', line)
            if m is not None:
                implementation = m.group(1)
                if is_reference:
                    implementation = "REFERENCE [%s]" % implementation
                else:
                    implementation = "STUDENT [%s]" % implementation
                runtime = float(m.group(2))
                runtimes[implementation] = [runtime]
    except Exception as e:
        print(e)
        print("%s solution failed correctness check!" % ("REFERENCE" if is_reference else "STUDENT"))
    return runtimes

def pretty_print(test_name, runtimes):
    print("Results for: %s" % test_name)
    for implementation in LIST_OF_IMPLEMENTATIONS_ORIG:
        if implementation in runtimes:
            print("%s\t%.3f" % (implementation, runtimes[implementation]))

def pretty_print_with_comparison(test_name, runtimes, perf_threshold, impl_perf_ok):
    print("Results for: %s" % test_name)
    
    print("%s%s%sPERF?" % (" " * 40, "{:<10}".format(AUTHORS[0]), "{:<12}".format(AUTHORS[1])))
    for impl in LIST_OF_IMPLEMENTATIONS:
        student_impl = AUTHORS[0] + " " + impl 
        ref_impl = AUTHORS[1] + " " + impl 
        student_time = runtimes[student_impl] if student_impl in runtimes else "Missing"
        ref_time = runtimes[ref_impl] if ref_impl in runtimes else "Missing"

        try:
            relative_perf = student_time / ref_time
        except:
            continue

        # Check the threshold
        perf_ok = relative_perf < perf_threshold
        feedback = "(OK)" if perf_ok else "(NOT OK)"

        if not perf_ok:
            impl_perf_ok[impl] = False

        print("{:<40}{:<10}{:<12}{:.2f}  {}".format(impl, student_time, ref_time, relative_perf, feedback))



if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Run task system performance tests')
    
    parser.add_argument('-n', '--num_threads', type=int,
                        default=TASKSYS_DEFAULT_NUM_THREADS,
                        help="Max number of threads that the task system can use. (%d by default)" % TASKSYS_DEFAULT_NUM_THREADS)
    parser.add_argument('-t', '--test_names', type=str, nargs='+',
                        default=[x[0] for x in LIST_OF_TESTS],
                        help='List of tests to run: %s' % ", ".join([
                            x[0] for x in LIST_OF_TESTS]))
    parser.add_argument('-a', '--run_async', action='store_true',
                        help='Run async tests')

    args = parser.parse_args()

    test_names_and_num_threads = []

    # Some tests directly specify the number of threads the task system should use. 
    # Other tests should configure the task system to use the default number of threads 
    for x in LIST_OF_TESTS:
        if x[0] not in args.test_names:
            continue

        if x[1] == UNSPECIFIED_NUM_THREADS:
            num_threads = args.num_threads
        else:
            num_threads = x[1]
        test_names_and_num_threads.append( (x[0], num_threads) )
        if args.run_async:
            PERF_THRESHOLD = 1.5 # Relax threshold for taskgraph
            test_names_and_num_threads.append( (x[0] + "_async", num_threads) )

    print("==============================================================="
          "=================")
    print("Running task system grading harness... (%d total tests)" % len(test_names_and_num_threads))
    print("  - Detected CPU with %d execution contexts" % multiprocessing.cpu_count())
    print("  - Task system configured to use at most %d threads" % args.num_threads)
    print("==============================================================="
          "=================")

    runtimes_of_test = {}
    impl_perf_ok = {impl: True for impl in LIST_OF_IMPLEMENTATIONS}

    # run all tests
    for (test_name, num_threads) in test_names_and_num_threads:
        
        print("==============================================================="
              "=================")
        print("Executing test: %s..." %  test_name)

        # Use the right binary for OSX / Linux
        if platform.system() == 'Darwin':
            # distinguish x86 and ARM
            if platform.machine() == "arm64":
                print("Reference binary: ./runtasks_ref_osx_arm")
                ref_cmd = "./%s_osx_arm -n %d" % (REFERENCE_BINARY_NAME, num_threads);
            else:
                print("Reference binary: ./runtasks_ref_osx_x86")
                ref_cmd = "./%s_osx_x86 -n %d" % (REFERENCE_BINARY_NAME, num_threads);
        else:
            if platform.machine() == "aarch64":
                print("Reference binary: ./runtasks_ref_linux_arm")
                ref_cmd = "./%s_linux_arm -n %d" % (REFERENCE_BINARY_NAME, num_threads);
            else:
                print("Reference binary: ./runtasks_ref_linux")
                ref_cmd = "./%s_linux -n %d" % (REFERENCE_BINARY_NAME, num_threads);
        student_cmd = "./%s -n %d" % (STUDENT_BINARY_NAME, num_threads);

        cmds = [ref_cmd, student_cmd]
        is_references = [True, False]
        all_runtimes = {}
        for i in range(NUM_TEST_RUNS):
            for (cmd, is_reference) in zip(cmds, is_references):
                cmd = "%s %s" % (cmd, test_name)
                runtimes = run_test(cmd, is_reference=is_reference)
                for key in runtimes:
                    if key not in all_runtimes:
                        all_runtimes[key] = []
                    all_runtimes[key] += runtimes[key]
        for key in all_runtimes:
            all_runtimes[key] = min(all_runtimes[key])
        pretty_print_with_comparison(test_name, all_runtimes, PERF_THRESHOLD, impl_perf_ok)
        
        runtimes_of_test[test_name] = all_runtimes

    # Compare student's implementation against reference
    print("==============================================================="
          "=================")
    print("Overall performance results")
    for impl in LIST_OF_IMPLEMENTATIONS:
        final_feedback = "All passed Perf" if impl_perf_ok[impl] else "Perf did not pass all tests"
        print("{:<40}: {}".format(impl, final_feedback))
```
