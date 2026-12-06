本页为 Stanford CS149 官方编程作业 **Assignment 2：从零构建任务执行库**（Building A Task Execution Library from the Ground Up）的完整中文精译与源码导读（官方截止时间：10 月 16 日周四晚 11:59；总分 **100 分**）。全文严格忠实于官方主手册 `README.md` 与并发入门教程 `tutorial/README.md`，并完整收录官方引用的 AWS 云端配置指南 `cloud_readme.md`、测试套件说明 `tests/README.md`、同步教程源码 `tutorial/tutorial.cpp` 以及 Part A / Part B 核心 Starter Code。

## 实验概述（Overview）

每个人都希望任务能够尽快完成，而在本实验中，你的目标正是实现这一点：你将从零编写一个 C++ 库，使应用程序提交的任务能够在多核 CPU 上以尽可能高的效率并行执行。

在实验的第一部分（**Part A**）中，你将实现一个支持**批量（数据并行）启动**（bulk / data-parallel launch）同一任务多个实例的任务执行库。这一机制类似于你在 [Assignment 1](../lab-asst1/) 中用于跨多核并行化代码的 [ISPC 任务启动机制](http://ispc.github.io/ispc.html#task-parallelism-launch-and-sync-statements)（ISPC task launch behavior）。

在实验的第二部分（**Part B**）中，你将扩展自己的任务运行时系统（task runtime system），使其能够执行更为复杂的**任务图**（task graphs）——其中某些任务的执行可能依赖于其他任务所产生的结果。这些依赖关系约束了你的任务调度系统（task scheduling system）能够安全并行运行哪些任务。在并行计算机器上调度数据并行任务图的执行，是众多主流并行运行时系统的核心特性，涵盖了广受欢迎的 [Threading Building Blocks（TBB）](https://github.com/intel/tbb) 库、[Apache Spark](https://spark.apache.org/)，以及 [PyTorch](https://pytorch.org/) 和 [TensorFlow](https://www.tensorflow.org/) 等现代深度学习框架。

本实验要求你掌握并亲手实践以下内容：

- 使用**线程池**（thread pool）管理并发任务执行；
- 使用**互斥锁**（mutexes）与**条件变量**（condition variables）等同步原语编排**工作线程**（worker threads）的执行；
- 实现一个能够准确遵循任务图所定义依赖关系的任务调度器（task scheduler）；
- 理解不同**工作负载**（workload）的特征，从而做出高效的任务调度决策。

官方建议先阅读 [C++ 并发同步入门教程](#c-并发同步入门教程tutorialreadmemd-全文)（即仓库中的 `tutorial/README.md`），以熟悉 C++ 标准库提供的同步原语。此外，浏览 [测试基准套件详细说明](#附录-b测试基准套件详细说明testsreadmemd-全文)（即 `tests/README.md`）也将有助于你全面了解任务库需要支撑的各类工作负载。

### 等等，我好像以前做过这个？（Wait, I Think I've Done This Before?）

你可能已经在 CS107 或 CS111 等课程中实现过线程池和任务执行库。然而，本实验提供了一次深入理解此类系统的独特机会：你将实现**多个版本的任务执行库**——有些不使用线程池，有些则采用不同机制的线程池。通过实现多种任务调度策略，并在不同工作负载上对比它们的实测性能，你将更深刻地理解在构建并行系统时各项关键设计抉择所带来的系统级影响。

---

## 环境配置（Environment Setup）

> **重要（Important）**：官方将在 **Amazon AWS `c7g.4xlarge`** 实例上对本实验进行评分——完整的虚拟机搭建步骤见官方 [`cloud_readme.md`](https://github.com/stanford-cs149/asst2/blob/master/cloud_readme.md)（下文 [附录 A](#附录-aaws-云端虚拟机配置指南cloudreadmemd-全文) 已全文译介）。请务必确保你的代码在该虚拟机上能够正常运行，因为最终性能测试与评分都将在此环境中执行。

实验初始代码（Starter Code）托管于 [GitHub](https://github.com/stanford-cs149/asst2)。请通过以下地址下载 Assignment 2 初始代码压缩包：

```text
https://github.com/stanford-cs149/asst2/archive/refs/heads/master.zip
```

> **重要（Important）**：**请勿修改**官方提供的 `Makefile`。擅自改动可能导致自动评分脚本运行失败。

---

## Part A：同步批量任务启动（Synchronous Bulk Task Launch）

在 [Assignment 1](../lab-asst1/) 中，你使用 ISPC 的任务启动原语一次性启动了 $N$ 个 ISPC 任务实例（`launch[N] myISPCFunction()`）。在本实验的第一部分中，你将在自己的任务执行库中实现类似功能。

首先，请熟悉 `itasksys.h` 中对 `ITaskSystem` 的定义。这一 [抽象类](https://www.tutorialspoint.com/cplusplus/cpp_interfaces.htm)（abstract class）规定了任务执行系统的对外接口，其中包含方法 `run()`，函数签名如下：

```cpp
virtual void run(IRunnable* runnable, int num_total_tasks) = 0;
```

`run()` 会执行指定任务的 `num_total_tasks` 个实例。由于单次函数调用会触发大批任务的执行，我们将每一次对 `run()` 的调用称为一次**批量任务启动**（bulk task launch）。

初始代码 `tasksys.cpp` 中提供了一个正确但串行的 `TaskSystemSerial::run()` 实现，用以示范任务系统如何通过 `IRunnable` 接口（定义位于 `itasksys.h`）来执行一次批量任务启动。请注意，在每次调用 `IRunnable::runTask()` 时，任务系统都会向任务传入当前任务标识符 `task_id`（一个介于 `0` 与 `num_total_tasks - 1` 之间的整数）以及本次批量任务启动的总任务数 `num_total_tasks`。任务的具体实现会利用这两个参数决定自身应当完成哪一部分计算工作。

关于 `run()` 有一条至关重要的语义约束：**它必须相对于调用线程同步执行**。换言之，当 `run()` 调用返回时，应用程序必须获得严格保证——任务系统已经彻底执行完毕本次批量任务启动中的**所有任务**。初始代码给出的串行版 `run()` 将全部任务放在调用线程上顺序执行，因此天然满足这一要求。

### 运行测试（Running Tests）

初始代码内置了一套调用你的任务系统的测试应用程序。有关测试框架所含用例的文字说明请查阅 `tests/README.md`（见下文 [附录 B](#附录-b测试基准套件详细说明testsreadmemd-全文)），测试本身的代码定义位于 `tests/tests.h`。要运行单个测试，可使用编译生成的 `runtasks` 可执行程序。例如，若要运行名为 `mandelbrot_chunked` 的测试（该测试通过一次批量任务启动计算 Mandelbrot 分形图像，每个任务负责图像中一段连续的行块），可执行：

```bash
./runtasks -n 16 mandelbrot_chunked
```

不同测试具有迥异的性能特征：有的每个任务计算量极小，有的则包含大量密集计算；有的每次启动会创建海量任务，有的只包含极少数任务；有时同一次启动内各任务的计算代价基本均等，而在另一些测试中，同一次批量启动内不同任务的代价差异悬殊。我们在 `tests/README.md` 中描述了大部分测试，同时强烈鼓励你直接阅读 `tests/tests.h` 的源码，以更透彻地了解所有测试的行为细节。

> **提示（Tip）**：在编码过程中，一个非常适合用来调试正确性的测试是 `simple_test_sync`。它的规模极小，不应用于性能评测，但足够精简，便于借助打印语句或调试器定位问题。具体实现请参阅 `tests/tests.h` 中的 `simpleTest` 函数。

官方鼓励你编写自己的测试用例，可参考 `tests/tests.h` 中的现有测试获取灵感。初始代码中还预留了一套测试骨架，由 `class YourTask` 和函数 `yourTest()` 组成，供你按需在其基础上扩展。对于你自行创建的测试，务必将其加入 `tests/main.cpp` 的测试函数表与测试名称表中，并相应更新变量 `n_tests`。请注意：你可以用自己的任务系统实现来运行自定义测试，但无法重新编译官方预编译参考实现来运行你的自定义测试。

命令行参数说明如下：

- `-n`：指定任务系统实现**最多可使用**的线程数。在上例中我们选择 `-n 16`，是因为 AWS `c7g.4xlarge` 实例的 CPU 具备 16 个硬件执行上下文（execution contexts）。通过命令行帮助选项（`-h`）可查看所有可用测试的完整列表。
- `-i`：指定性能测量期间重复运行测试的次数。为了获得准确的性能读数，`./runtasks` 会多次运行同一测试并记录多次运行中的**最小耗时**（minimum runtime）。通常默认值即可满足需求；增大该值可能得到更稳定的测量结果，但相应会拉长总测试耗时。

此外，官方还提供了评分阶段用于衡量性能的自动化测试框架（test harness）：

```bash
>>> python3 ../tests/run_test_harness.py
```

该测试框架支持的命令行参数如下：

```bash
>>> python3 run_test_harness.py -h
usage: run_test_harness.py [-h] [-n NUM_THREADS]
                           [-t TEST_NAMES [TEST_NAMES ...]] [-a]

Run task system performance tests

optional arguments:
  -h, --help            show this help message and exit
  -n NUM_THREADS, --num_threads NUM_THREADS
                        Max number of threads that the task system can use. (16
                        by default)
  -t TEST_NAMES [TEST_NAMES ...], --test_names TEST_NAMES [TEST_NAMES ...]
                        List of tests to run
  -a, --run_async       Run async tests
```

运行后会生成如下所示的详细性能对比报告：

```bash
>>> python3 ../tests/run_test_harness.py -t super_light super_super_light
python3 ../tests/run_test_harness.py -t super_light super_super_light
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

在上述输出中，`PERF` 表示你的实现耗时与参考实现耗时之比，即：

$$\text{PERF} = \frac{T_{\text{student}}}{T_{\text{reference}}}$$

因此，数值小于 `1.00` 说明你的任务系统实现比官方参考实现更快。

> **提示（Tip）**：Mac 用户请注意——尽管仓库为 Part A 和 Part B 都附带了 macOS 平台的参考可执行文件，但最终评分使用的是 Linux 二进制程序，因此强烈建议在提交前务必登录 AWS 实例复核你的实现。如果在本地测试，搭载 Apple Silicon（M1 及更新芯片）的 Mac 请使用 `runtasks_ref_osx_arm`，其余 Intel Mac 请使用 `runtasks_ref_osx_x86`。

> **重要（Important）**：官方将在 AWS ARM 实例上使用 `runtasks_ref_linux_arm` 版本的参考实现来评分。请务必确认你的代码在 AWS ARM 实例上能够正确编译与运行。

### 你需要完成的工作（What You Need To Do — Part A）

你的任务是实现一个能够高效利用多核 CPU 的任务执行引擎。评分将同时考察**正确性**（必须正确执行全部任务）与**性能**。这是一项颇具乐趣但也绝非易事的编程挑战。为了帮助你循序渐进地推进，在完成 Part A 时，我们将引导你依次实现三个复杂度与性能逐级提升的任务系统版本，它们对应的类定义位于 `tasksys.cpp` 与 `tasksys.h` 中：

- `TaskSystemParallelSpawn`
- `TaskSystemParallelThreadPoolSpinning`
- `TaskSystemParallelThreadPoolSleeping`

**请在 `part_a/` 子目录中编写你的 Part A 实现，并与对应的参考实现（`part_a/runtasks_ref_*`）进行对照验证。**

> **工程建议（Pro tip）**：请注意下文说明所体现的“先做最简单改进”的迭代思路。每一步都会提升任务执行系统的实现复杂度，但在完成每一步之后，你都应当拥有一个功能完备且完全正确的任务运行时系统。

此外，官方还要求你**至少自行编写一个测试**（可用于检验正确性或性能），具体方法参见上文 [运行测试](#运行测试running-tests) 一节。

#### Step 1：迈向并行任务系统（Move to a Parallel Task System）

**本步骤请实现 `TaskSystemParallelSpawn` 类。**

初始代码已在 `TaskSystemSerial` 中给出了可正常运行的串行任务系统实现。在这一步中，你需要扩展该实现，使一次批量任务启动能够以并行方式执行。

- 你需要创建额外的控制线程（threads of control）来分担批量任务启动中的计算工作。请注意，`TaskSystem` 构造函数接收参数 `num_threads`，它规定了你的实现用于运行任务的**最大工作线程数**。
- 本着“先做最简单方案”的原则，建议在每次进入 `run()` 时创建工作线程，并在 `run()` 返回前由主线程调用 `join()` 回收这些线程。这是一种正确但会因频繁创建线程而引入显著开销的实现方式。
- 你打算如何把任务分配给各个工作线程？应当采用**静态分配**（static assignment）还是**动态分配**（dynamic assignment）？
- 你的任务执行系统内部是否存在需要加以保护、以防多线程同时读写的共享变量（内部状态）？

#### Step 2：使用线程池避免频繁创建线程（Avoid Frequent Thread Creation Using a Thread Pool）

**本步骤请实现 `TaskSystemParallelThreadPoolSpinning` 类。**

Step 1 的实现会在每次调用 `run()` 时重新创建线程，当单个任务的计算代价很低时，这部分线程创建开销会显得格外突出。因此，本步骤建议转向**线程池**（thread pool）架构——让任务执行系统提前一次性创建好全部工作线程（例如在 `TaskSystem` 构造期间，或在首次调用 `run()` 时）。

- 作为初始线程池设计，建议让工作线程持续运行在一个循环中，不断轮询检查是否有更多工作等待执行（让线程进入 `while` 循环持续检查直至条件成立的做法通常称为**自旋**，即 spinning）。工作线程应当如何判断当前是否有工作可执行？
- 引入常驻线程池后，确保 `run()` 满足所要求的同步返回语义不再是一件理所当然的事。你需要如何改造 `run()` 的实现，才能准确判断本次批量任务启动中的所有任务均已完成？

#### Step 3：无任务时令线程休眠（Put Threads to Sleep When There is Nothing to Do）

**本步骤请实现 `TaskSystemParallelThreadPoolSleeping` 类。**

Step 2 实现的一个明显缺陷在于：线程在“自旋”等待可做之事的过程中，依然会持续占用 CPU 核心的执行资源。例如，空闲的工作线程可能在空转等待新任务到来；又如，主线程可能在空转等待工作线程完成全部任务以便从 `run()` 返回。由于这些线程并没有执行有效计算却消耗着宝贵的 CPU 资源，整体性能会因此受损。

在 Part A 的最后一步，我们希望你通过在线程所等待的条件尚未满足时令其**休眠**（sleep），进一步提升任务系统的执行效率。

- 你的实现可以选择借助**条件变量**（condition variables）来达成这一目标。条件变量是一种同步原语，能够让线程在等待某个条件成立期间进入休眠（不占用任何 CPU 计算资源），待其他线程发出信号（signal）唤醒等待线程后，再重新检查所等待的条件是否已经满足。例如：当没有任务可执行时，可以让工作线程休眠（避免与正在执行有用工作的线程争抢 CPU 资源）；类似地，调用 `run()` 的主应用线程也可以在等待工作线程完成当前批量启动的全部任务期间进入休眠（否则持续自旋的主线程会从工作线程手中夺走 CPU 资源！）。
- 本步骤的实现中很可能潜藏微妙的**竞态条件**（race conditions），你必须周密考量线程行为之间可能出现的各种执行交错（interleavings）。
- 建议自行编写额外的测试用例来充分检验你的系统。**初始代码虽然包含了评分脚本用于考核性能的工作负载，但在评估代码正确性时，官方还将使用一批未随初始代码提供的更广泛的工作负载！**

---

## Part B：支持任务图执行（Supporting Execution of Task Graphs）

在实验的 Part B 中，你将扩展 Part A 的任务系统实现，使其支持**异步启动**（asynchronous launch）可能依赖于先前任务的批量任务。这些任务间依赖关系构成了调度约束，你的任务执行库必须严格遵守。

为此，`ITaskSystem` 接口提供了额外的方法：

```cpp
virtual TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps) = 0;
```

`runAsyncWithDeps()` 与 `run()` 类似，同样用于批量启动 `num_total_tasks` 个任务，但它在以下关键方面与 `run()` 存在本质区别。

### 异步任务启动（Asynchronous Task Launch）

首先，通过 `runAsyncWithDeps()` 创建的任务会相对于调用线程**异步**（asynchronously）执行。这意味着 `runAsyncWithDeps()` 应当**立即返回**给调用者，即便其中的任务尚未执行完毕（甚至尚未开始）。该方法会返回一个与本次批量任务启动相关联的唯一标识符 `TaskID`。

调用线程可以通过调用 `sync()` 来确认先前的批量任务启动何时真正完成：

```cpp
virtual void sync() = 0;
```

**只有当所有先前提交的批量任务启动所关联的全部任务都已完成执行时，`sync()` 才能返回调用者。** 例如，考虑下面这段代码：

```cpp
// assume taskA and taskB are valid instances of IRunnable...

std::vector<TaskID> noDeps;  // empty vector

ITaskSystem *t = new TaskSystem(num_threads);

// bulk launch of 4 tasks
TaskID launchA = t->runAsyncWithDeps(taskA, 4, noDeps);

// bulk launch of 8 tasks
TaskID launchB = t->runAsyncWithDeps(taskB, 8, noDeps);

// at this point tasks associated with launchA and launchB
// may still be running

t->sync();

// at this point all 12 tasks associated with launchA and launchB
// are guaranteed to have terminated
```

正如上述注释所示，在调用线程执行 `sync()` 之前，无法保证此前调用 `runAsyncWithDeps()` 提交的任务已经执行完毕。准确来说，`runAsyncWithDeps()` 只是告知任务系统需要执行一次新的批量任务启动，而你的实现拥有在下一次 `sync()` 调用之前任意时刻调度执行这些任务的自由度。请注意，这一规范意味着并不保证你的实现会先于 `launchB` 启动 `launchA` 中的任务！

### 显式依赖支持（Support for Explicit Dependencies）

`runAsyncWithDeps()` 的第二个核心特性在于它的第三个参数 `deps`：这是一个由 `TaskID` 构成的向量，其中的每个标识符都必须对应此前通过 `runAsyncWithDeps()` 提交的某次批量任务启动。该向量指明了当前批量任务启动所依赖的前置任务。**因此，在依赖向量 `deps` 所列出的全部前置批量启动中的所有任务彻底完成之前，你的任务运行时绝对不能开始执行当前批量任务启动中的任何一个任务！** 例如，考虑下面这段代码：

```cpp
std::vector<TaskID> noDeps;  // empty vector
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

上述代码包含四次批量任务启动（`taskA`：128 个任务；`taskB`：2 个任务；`taskC`：6 个任务；`taskD`：32 个任务）。可以看到，`launchB` 与 `launchC` 均依赖于 `launchA`，而 `launchD` 同时依赖于 `launchB` 与 `launchC` 的结果。因此，尽管任务运行时可以按任意顺序（包括同时并行）处理属于 `launchB` 和 `launchC` 的任务，但这两批任务中的所有任务都必须在 `launchA` 的全部任务完成之后才能开始执行，并且它们必须全部完成后，运行时才能开始执行 `launchD` 中的任何任务。

我们可以将这些依赖关系直观地描绘为一张**任务图**（task graph）。任务图是一个**有向无环图**（directed acyclic graph，简称 DAG），图中的每个节点对应一次批量任务启动，从节点 $X$ 指向节点 $Y$ 的有向边表示 $Y$ 依赖于 $X$ 的输出。上述代码对应的任务图如下所示（对应官方仓库中的 `figs/task_graph.png`）：

```text
                   +-------------------------+
                   |         launchA         |
                   |   (taskA, 128 tasks)    |
                   +-------------------------+
                        /               \
                       v                 v
       +-----------------------+ +-----------------------+
       |        launchB        | |        launchC        |
       |    (taskB, 2 tasks)   | |    (taskC, 6 tasks)   |
       +-----------------------+ +-----------------------+
                        \               /
                         v             v
                   +-------------------------+
                   |         launchD         |
                   |    (taskD, 32 tasks)    |
                   +-------------------------+
```

请注意，如果在一台拥有 8 个硬件执行上下文的 Myth 机器上运行上述示例，能够将 `launchB` 与 `launchC` 中的任务**同时并行调度**将极具价值——因为单靠 `launchB`（2 个任务）或单靠 `launchC`（6 个任务），都无法独自填满整台机器的全部执行资源，而二者并发执行（$2 + 6 = 8$）正好能够充分利用全部核心。

### 测试方法（Testing — Part B）

所有带有 `Async` 后缀的测试均用于检验 Part B。评分测试框架涵盖的测试子集详见 `tests/README.md`（见 [附录 B](#附录-b测试基准套件详细说明testsreadmemd-全文)），全部测试的代码定义位于 `tests/tests.h`，并在 `tests/main.cpp` 中注册列出。为了便于调试正确性，官方提供了一个小规模测试 `simple_test_async`（参见 `tests/tests.h` 中的 `simpleTest` 函数），其规模足够小，可直接使用打印日志或在 `simpleTest` 内部设置断点进行排查。

官方同样鼓励你自行编写更多测试用例，可参阅 `tests/tests.h` 中的现有测试，或基于骨架 `class YourTask` 与 `yourTest()` 扩展。请记得将自定义测试添加到 `tests/main.cpp` 的测试列表与名称列表中，并相应调整 `n_tests`。注意：你可以用自己的实现运行自定义测试，但无法重新编译官方参考实现来运行它们。

### 你需要完成的工作（What You Need To Do — Part B）

你必须在 Part A 所实现的休眠线程池版本基础上进行扩展，正确实现 `TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps()` 与 `TaskSystemParallelThreadPoolSleeping::sync()`。同时，官方要求你至少编写一个测试（检验正确性或性能均可，详见上文测试说明）。需要澄清的是：你**必须**在实验报告中介绍你所编写的测试，但自动评分系统**不会**直接测试你的自定义测试代码。

**在 Part B 中，你无需实现其他 `TaskSystem` 类。**

与 Part A 类似，官方提供了以下入门提示：

- 你可以将 `runAsyncWithDeps()` 的行为理解为：把一条对应本次批量任务启动的记录（或对应本次启动中每个具体任务的若干记录）压入某个“工作队列”（work queue）。一旦待执行工作的记录入队，`runAsyncWithDeps()` 即可立即返回调用者。
- Part B 的核心难点在于做好精确的依赖状态记账（bookkeeping）。当某次批量任务启动中的全部任务都执行完毕时，系统必须执行哪些更新操作？（这正是下游新任务得以解锁、变为可运行状态的关键时刻。）
- 在实现中维护两类数据结构会非常有帮助：（1）一种表示**等待中任务**的数据结构，用于存放已经通过 `runAsyncWithDeps()` 提交、但因其所依赖的前置任务仍在运行而暂不可执行的任务；（2）一个**就绪队列**（ready queue），用于存放不再等待任何前置任务、只要有空闲工作线程即可安全取走执行的任务。
- 在生成唯一的批量任务启动 ID（`TaskID`）时，无需担心整数溢出回绕问题——测试不会向你的任务系统提交超过 $2^{31}$ 次批量任务启动。
- 你可以假设任何测试程序要么只调用 `run()`，要么只调用 `runAsyncWithDeps()`（加 `sync()`）；也就是说，你无需处理 `run()` 调用必须等待所有先前 `runAsyncWithDeps()` 调用完成的混合场景。请注意，这一假设意味着你可以直接借助适当的 `runAsyncWithDeps()` 与 `sync()` 调用来实现 `run()`。
- 你可以假设系统中唯一存在的多线程并发均来自你的任务系统实现所创建和使用的线程；也就是说，测试程序不会在外部另行派生多个线程并从这些线程并发调用你的任务系统接口。

**请在 `part_b/` 子目录中编写你的 Part B 实现，并与对应的参考实现（`part_b/runtasks_ref_*`）进行对照验证。**

---

## 评分标准（Grading）

本实验总计 **100 分**，分值分配如下：

| 评分模块 | 具体考核项 | 分值 | 性能达标要求 |
| :--- | :--- | :---: | :--- |
| **Part A**（50 分） | `TaskSystemParallelSpawn::run()` 正确性 5 分 + 性能 5 分 | 10 分 | 不超过参考实现耗时的 20%（$\text{PERF} \le 1.20$） |
| **Part A**（50 分） | `TaskSystemParallelThreadPoolSpinning::run()` 正确性 10 分 + 性能 10 分 | 20 分 | 不超过参考实现耗时的 20%（$\text{PERF} \le 1.20$） |
| **Part A**（50 分） | `TaskSystemParallelThreadPoolSleeping::run()` 正确性 10 分 + 性能 10 分 | 20 分 | 不超过参考实现耗时的 20%（$\text{PERF} \le 1.20$） |
| **Part B**（40 分） | `TaskSystemParallelThreadPoolSleeping` 的 `runAsyncWithDeps()`、`run()`、`sync()` 正确性 | 30 分 | 仅考核 `Parallel + Thread Pool + Sleep` |
| **Part B**（40 分） | `TaskSystemParallelThreadPoolSleeping` 的 `runAsyncWithDeps()`、`run()`、`sync()` 性能 | 10 分 | 不超过参考实现耗时的 50%（$\text{PERF} \le 1.50$） |
| **Writeup**（10 分） | 实验分析报告 PDF（详见 [提交说明](#提交说明handin)） | 10 分 | — |

说明与补充规则：

- **Part B 测试过滤**：在 Part B 中，你可以忽略 `Parallel + Always Spawn` 与 `Parallel + Thread Pool + Spin` 的测试结果，只需确保 `Parallel + Thread Pool + Sleep` 通过每一个测试用例即可。
- **性能分前提**：对于每一项测试，Part A 耗时在官方参考实现 **20% 以内**、Part B 耗时在官方参考实现 **50% 以内**即可获得满分性能分。**只有在返回正确结果的前提下，才会授予性能分。**
- **隐藏正确性测试**：如前所述，官方在评估代码正确性时，还可能使用未随初始代码发布的更多额外工作负载进行测试。

---

## 提交说明（Handin）

请通过 [Gradescope](https://www.gradescope.com/) 提交你的作业成果，内容应同时包含任务系统源码与描述你设计的实验报告。提交物应包含以下 5 个文件：

- `part_a/tasksys.cpp`
- `part_a/tasksys.h`
- `part_b/tasksys.cpp`
- `part_b/tasksys.h`
- 实验报告 PDF（提交至 Gradescope 上对应的 write-up 作业项）

### 代码提交（Code Handin）

请将源码文件 `part_a/tasksys.cpp`、`part_a/tasksys.h` 与 `part_b/tasksys.cpp`、`part_b/tasksys.h` 打包为压缩文件提交。你可以新建一个目录（例如 `asst2_submission`），在其下建立 `part_a` 和 `part_b` 两个子目录并放入对应文件，随后运行：

```bash
tar -czvf asst2.tar.gz asst2_submission
```

将生成的**压缩文件** `asst2.tar.gz` 上传至 Gradescope 的 *Assignment 2 (Code)* 作业项。

提交源码前，请务必确认所有代码均可正常编译并运行！评分环境应当能够在将你的文件放入干净的初始代码目录树后，直接执行 `make` 并运行程序，而无需任何人工干预。

官方评分脚本会运行初始代码中提供的检查程序来评定性能分，同时还会**在未随初始代码提供的其他应用程序上运行你的代码，以进一步检验正确性**。评分脚本将在作业截止日期**之后**统一运行。

### 报告提交（Writeup Handin）

请向 Gradescope 的 *Assignment 2 (Write-up)* 作业项提交一份简明的实验报告，逐项回答以下三个问题：

1. **描述你的任务系统实现（约 1 页即可）**。除概述其整体工作原理外，请务必明确回答以下问题：
   - 你决定如何管理线程？（例如：是否实现了线程池？）
   - 你的系统如何将任务分配给工作线程？你采用的是静态分配还是动态分配？
   - 在 Part B 中，你如何追踪依赖关系，以确保任务图能够按正确顺序执行？
2. **分析简单实现有时不亚于甚至优于复杂实现的现象**。在 Part A 中，你可能已经注意到，较为简单的任务系统实现（例如完全串行的实现，或者每次启动都重新创建线程的实现）在某些测试上的表现与更高级的实现不相上下，甚至更胜一筹。请结合具体测试案例解释背后的原因：例如，在哪些情况下串行任务系统实现表现最好？为什么？在哪些情况下“每次启动新建线程”的实现能与采用线程池的高级并行实现旗鼓相当？又在哪些情况下表现明显落后？
3. **描述你为本实验自行实现的一个测试**。该测试执行什么计算？它旨在检验什么问题？你是如何验证自己的任务系统在该测试上表现良好的？你新增的这一测试结果是否促使你修改了任务系统的实现？

---

## C++ 并发同步入门教程（`tutorial/README.md` 全文）

在完成编程作业 Assignment 2 时，你必然需要创建多线程，并且很可能会用到两类核心同步原语：**互斥锁**（mutexes）与**条件变量**（condition variables）。以下笔记将详细讲解这两种同步机制。

初始代码中的 `tutorial/tutorial.cpp` 提供了创建 C++ 线程、对互斥锁加锁/解锁以及使用条件变量的基础示例（完整源码附于本节末尾）。

### 创建 C++ 线程（Creating C++ Threads）

在 C++ 中创建新线程非常简单：应用程序只需构造新的 `std::thread` 对象实例即可。例如，在下面这段代码中，主线程创建了两个执行 `my_func` 函数的新线程（注意函数 `my_func` 及其参数被直接传给 `std::thread` 的构造函数）。主线程随后调用 `join()`，以等待所派生的线程执行结束。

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

关于 `std::thread` 的完整官方文档请参阅：<https://en.cppreference.com/w/cpp/thread/thread>。

其他实用的 C++11 线程创建教程：

- <https://www.geeksforgeeks.org/multithreading-in-cpp/>

### 互斥锁（Mutexes）

C++ 标准库提供了互斥锁同步原语 `std::mutex`，用于保护共享数据免受多个应用线程的同时访问（注：mutex 是 “mutual exclusion” 即“互斥”的缩写）。

官方文档：<https://en.cppreference.com/w/cpp/thread/mutex>

你在 CS110 等先修课程中应该已经接触过互斥锁。线程通过调用 `mutex::lock()` 对互斥锁加锁；如果锁当前被其他线程持有，调用线程将阻塞直至成功获取锁。当 `lock()` 返回调用者时，可以保证当前调用线程持有该锁。线程则通过调用 `mutex::unlock()` 释放锁。

为了减少手工管理锁所带来的常见缺陷（例如忘记解锁），C++ 标准库提供了多种封装类（wrapper classes），建议查阅 [`std::unique_lock`](https://en.cppreference.com/w/cpp/thread/unique_lock) 与 [`std::lock_guard`](https://en.cppreference.com/w/cpp/thread/lock_guard) 的定义。例如，`std::lock_guard` 会在构造时自动对指定的互斥锁加锁，并在离开作用域析构时自动解锁。

建议阅读 `tutorial/tutorial.cpp` 中的 `mutex_example()` 函数，它展示了使用互斥锁保护共享计数器更新的简明示例：在此例中，互斥锁确保了对计数器的“读—改—写”（read-modify-write）操作以原子方式完成。

### 条件变量（Condition Variables）

条件变量维护着一组正在等待某个条件成立（例如某个事件发生）的线程列表，并允许其他线程通知（notify）这些等待线程目标事件已经发生。将条件变量与互斥锁配合使用，即可在线程间实现简洁高效的事件通知机制。

条件变量主要有两类操作：`wait()` 与 `notify()`（在 C++ 标准库中对应 `notify_one()` 与 `notify_all()`）。

线程调用 `wait(lock)` 表示它希望休眠等待，直至收到来自其他线程的通知。请注意，调用 `wait()` 时需要传入一个互斥锁（封装在 `std::unique_lock` 中）：进入休眠前系统会原子地释放该锁；当该线程收到通知被唤醒时，条件变量会在返回前重新获取该锁。这意味着一旦 `wait()` 调用返回，调用线程便自动成为该锁的当前持有者。通常，这把锁正是用来保护某个共享状态的，唤醒后的线程紧接着就需要检查该共享变量以确认自己等待的条件是否真正成立。

例如，在 `tutorial/tutorial.cpp` 的示例代码中，程序创建了 $N$ 个线程：其中 $N - 1$ 个线程等待线程 0 的通知，收到通知被唤醒后，它们在共享互斥锁的保护下以原子方式递增一个共享计数器。

在条件变量上调用 `notify_one()`（原文简称为 `notify()`）会精准唤醒**一个**正在该条件变量上等待的线程，而调用 `notify_all()` 则会唤醒**所有**正在该条件变量上等待的线程。请注意观察 `tutorial/tutorial.cpp` 中的写法：线程 0 在向所有等待线程发送唤醒信号之前，先释放了保护计数器的互斥锁。

> **思考题**：在你自己的任务执行系统实现中，应该如何使用 `notify_all()`？试想这样一个场景——所有工作线程当前都在休眠等待下一次批量任务启动，此时应用程序调用了 `run()` 并提交了一批待执行的新任务。

延伸参考资料：

- <https://www.modernescpp.com/index.php/condition-variables>

### C++ 原子操作（C++ Atomics）

C++ 还提供了一种令变量操作具备原子性的简洁方式——直接声明 `std::atomic<T>` 类型的变量即可。例如，若要创建一个支持原子自增的整型变量，只需定义：

```cpp
std::atomic<int> my_counter;
```

此后，诸如 `my_counter++` 之类的操作将由语言与底层硬件保证以原子方式执行。更多细节请参阅：<https://en.cppreference.com/w/cpp/atomic/atomic>。

### 同步教程完整源码：`tutorial/tutorial.cpp`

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

## 附录 A：AWS 云端虚拟机配置指南（`cloud_readme.md` 全文）

为了完成性能测试，你需要在 Amazon Web Services（AWS）的虚拟机实例上运行本实验（课程组会提供可用于计费的学生优惠券）。以下是搭建与使用 AWS 环境的完整步骤。

> **注意（Note）**：每天结束工作后，请务必**关闭**（SHUT DOWN）你的 AWS 实例，以免整夜运行消耗完学生配额！

### 创建虚拟机（Creating a VM）

1. 登录 `us-west-2` 区域的 [AWS EC2 控制台](https://us-west-2.console.aws.amazon.com/ec2/home?region=us-west-2#Home)，点击 `Launch instance` 按钮。
   > **提示（Tip）**：建议绝大多数日常开发工作在本地或 Myth 机器上完成，仅在性能调优与最终核验阶段使用 AWS 虚拟机。
2. 选择操作系统镜像（AMI）：`Ubuntu Server 24.04 LTS (HVM), SSD Volume Type`。
3. 选择实例规格（Instance Type）：**`c7g.4xlarge`**。
   > **提示（Tip）**：如果在本地或 Myth 完成大部分编码后确实需要在 AWS 上反复试验，可先选用更经济的 **`c7g.xlarge`** 实例（4 个 CPU 核心）。
   >
   > **重要（Important）**：`c7g.4xlarge` 实例的计费约为 **0.58 美元/小时**；如果整天忘记关闭，将消耗掉 **13.92 美元**的 AWS 学生配额。不使用时请务必及时停机！
4. 将存储卷（Volume）大小修改为 **64 GB**，以确保有足够空间安装本实验所需的编译与运行软件包。
5. 创建登录密钥对：在 `Key pair (login)` 区域点击 `Create a new key pair`，自定义密钥名称并下载私钥文件 `<key_name>.pem` 至本地，后续将用它登录刚创建的虚拟机实例。
6. 核对全部配置详情后点击启动实例（Launch instance）。
7. 实例启动并分配公网 IP 后即可通过 **SSH** 登录。进入实例详情页，点击 `Connect` 按钮并切换至 SSH 标签页即可查看公网 IPv4 DNS 名称。首先运行 `chmod 400 path/to/key_name.pem` 收紧私钥文件权限，随后使用以下命令登录：

```bash
ssh -i path/to/key_name.pem ubuntu@<public_dns_name>
```

> **警告（Warning）**：创建实例后，如果中途需要离开电脑，请务必先停止实例。放任实例处于运行状态可能耗尽学生配额并产生额外费用。

### 配置虚拟机软件环境（Setting up the VM environment）

8. 通过 SSH 登录实例后，安装开发与测试所需的基础工具包：

```bash
sudo apt update
sudo apt install make g++ python3 # Required
sudo apt install vim
```

9. 将[初始代码](https://github.com/stanford-cs149/asst2/archive/refs/heads/master.zip)下载到本地计算机，初始化你自己的 [Git 仓库](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)（或其他版本控制系统）并**务必设为私有仓库（private）**，再在 AWS 虚拟机中克隆该仓库进行同步开发。

### 从 AWS 取回代码（Fetching your code from AWS）

如确有需要，可使用 `scp` 将虚拟机中的文件拷贝回本地：

```bash
scp -i path/to/key_name.pem ubuntu@<public_dns_name>:/path/to/file /path/to/local_file
```

官方强烈建议在本地与云端之间通过 Git 等版本控制系统同步代码，不推荐用 `scp` 替代版本控制传输代码。

### 停止虚拟机（Stopping the VM）

10. 使用完毕后，在实例详情页点击 `Instance state`，选择 `Stop instance` 即可停止实例；也可以在 SSH 会话中直接运行 `sudo shutdown -P now`。

请注意区分 **Stop** 与 **Terminate**：执行 **Terminate**（终止）会永久删除实例及其关联的所有文件，而 **Stop**（停止）则会保留磁盘数据且不再收取计算实例小时费。

> **警示（Caution）**：最后再次强调——**不使用时请务必关闭实例**。若因任何原因超出分配的 AWS 额度，课程组无法保证追加额外配额或报销超额费用。

---

## 附录 B：测试基准套件详细说明（`tests/README.md` 全文）

测试框架 `run_test_harness.py` 共包含以下 11 组基准测试（此外，`tests/tests.h` 与 `tests/main.cpp` 中还定义了 `simple_test_sync`、`simple_test_async`、`simple_run_deps_test`、`strict_diamond_deps_async`、`strict_graph_deps_small_async`、`strict_graph_deps_med_async`、`strict_graph_deps_large_async` 等额外用例，可直接通过 `../part_*/runtasks` 二进制程序运行）：

| 测试名称 | 批量启动次数 | 每批任务数 | 负载规模与调度特征概览 |
| :--- | :---: | :---: | :--- |
| `SuperSuperLight` | 400 | 64 | $2^{15}$ 元素双缓冲交替拷贝；单任务极轻，检验最小调度开销 |
| `SuperLight` | 400 | 64 | $2^{15}$ 元素双缓冲交替递增拷贝；极轻计算负载 |
| `PingPongEqual` | 400 | 64 | $2^{19}$ 元素双缓冲交替递增拷贝；各任务工作量均衡 |
| `PingPongUnequal` | 400 | 64 | $2^{19}$ 元素双缓冲交替递增拷贝；任务工作量不均，检验负载均衡 |
| `RecursiveFibonacci` | 30 | 256 | 极度计算密集的递归斐波那契计算 |
| `MathOperationsInTightForLoop` | 2000 | 16 | 输出长度 512，单任务 32 次密集数学运算；异步版为串行依赖链 |
| `MathOperationsInTightForLoopFewerTasks` | 2000 | 9 | 总量同上（512 份工作），仅分给 9 个任务且负载略有不均 |
| `MathOperationsInTightForLoopFanIn` | 256 + 1 | 64（计算） | 256 批独立数学计算（输出 2048）+ 1 批汇聚全部 256 批结果的向量求和归约 |
| `MathOperationsInTightForLoopReductionTree` | 32 + 树归约 | 64（计算） | 32 批数学计算（输出 16384）+ 二叉树层级两两向量加归约 |
| `SpinBetweenRunCalls` | 3 | 1, 2, 1 | 极轻任务 + 2 个 $\text{Fib}(40)$ 中等任务 + 极轻任务；暴露空闲自旋开销 |
| `MandelbrotChunked` | 1 | 128 | 单次批量启动 128 个任务按连续行块计算 Mandelbrot 分形图像 |

各基准测试的官方完整说明如下：

1. **`SuperSuperLight`**：分配两个大小各为 $2^{15}$ 个元素的缓冲区，每次迭代交替方向将元素从一个缓冲区直接拷贝到另一个缓冲区。共包含 400 次批量任务启动，每次启动 64 个任务。
2. **`SuperLight`**：分配两个大小各为 $2^{15}$ 个元素的缓冲区，交替方向将数据从一个缓冲区拷贝到另一个缓冲区；每个任务在写入输出缓冲区之前会对输入缓冲区的元素执行自增操作。共包含 400 次批量任务启动，每次启动 64 个任务。
3. **`PingPongEqual`**：分配两个大小各为 $2^{19}$ 个元素的缓冲区，交替方向执行自增拷贝，且各任务之间的工作量分配完全均衡。共包含 400 次批量任务启动，每次启动 64 个任务。
4. **`PingPongUnequal`**：与 `PingPongEqual` 结构相同，但为部分任务分配了比其他任务更多的计算工作量（用于考察动态任务分配与负载均衡能力）。
5. **`RecursiveFibonacci`**：采用极度计算密集的递归方法计算斐波那契数。整个计算由 30 次批量任务启动构成，每次启动包含 256 个任务。
6. **`MathOperationsInTightForLoop`**：每个任务不依赖外部输入，而是执行 32 次包含指数、对数、乘法和加法的计算密集型数学运算，并将每次运算结果写入输出数组中对应的独立索引位置。每次批量启动包含 16 个任务，对应大小为 512 的输出数组，共执行 2000 次批量任务启动。在带依赖的异步测试版本中，每次批量启动都依赖于前一次批量启动。
7. **`MathOperationsInTightForLoopFewerTasks`**：与 `MathOperationsInTightForLoop` 类似，但将每次批量启动中的 512 份工作仅划分给 9 个任务执行。因此每个任务承担的计算份额更大，且不同任务之间的工作量略有差异。
8. **`MathOperationsInTightForLoopFanIn`**：包含两类任务。第一类是与 `MathOperationsInTightForLoop` 相同的计算密集型数学运算：共 256 次批量启动，每次包含 64 个任务，写入大小为 2048 的输出数组。第二类是位于末尾的单次加法归约（add-reduce）操作，该归约依赖于前述全部 256 批密集数学任务，并对所有批次的输出向量执行按元素求和，因此归约的输入规模为 $256 \times 2048$，输出向量大小为 2048。
9. **`MathOperationsInTightForLoopReductionTree`**：与 `MathOperationsInTightForLoopFanIn` 类似，但并非在最后执行一次性的大扇入归约，而是以**二叉树结构**（binary-tree structure）逐层执行加法归约：每个归约节点将两次前置批量任务启动的结果相加，并依赖于这两个前置操作（它们要么同为逐元素数学运算，要么同为下一层的加法归约）。其中数学运算共包含 32 次批量启动，每次 64 个任务，写入大小为 16384 的输出数组；每次加法归约读取大小为 32768 的输入数组并输出大小为 16384 的数组。
10. **`SpinBetweenRunCalls`**：共包含三次批量任务启动——第一次启动 1 个极轻任务，仅将单个数值拷贝到输出数组；第二次启动 2 个中等重量的任务，各自以递归方式计算第 40 个斐波那契数；第三次再次启动 1 个极轻任务。在异步版本中，最后一次批量启动同时依赖于前两次启动。
11. **`MandelbrotChunked`**：通过单次批量启动中的 128 个任务计算 [Mandelbrot 分形](https://en.wikipedia.org/wiki/Mandelbrot_set) 图像，将问题按输出图像的连续行块（contiguous chunks of rows）拆分给各个任务。每个任务的输入为视窗参数与分形迭代配置，输出为存储分形图像的数组，整体属于计算密集型负载。值得注意的是，由于整个测试只执行**一次**批量任务启动，因此使用线程池的实现与每次 `run()` 重新派生线程的实现应当展现出相近的性能。

---

## 附录 C：核心官方接口与初始骨架源码

以下原样保留 Assignment 2 仓库中最核心的接口定义文件与 Part A / Part B 任务系统启动骨架，便于对照手册逐行研读。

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

### `part_a/tasksys.h`（与 `part_b/tasksys.h` 初始定义一致）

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
