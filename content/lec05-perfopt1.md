本讲为 Stanford CS149（Fall 2025）第 5 讲《性能优化第一部分：工作分配与调度》（*Performance Optimization Part 1: Work Distribution and Scheduling*，对应讲义 `05_progperf1.pdf`，共 63 页）。本讲承接第 4 讲的并行程序四步设计流程（分解、分配、编排、映射）与 SPMD 网格求解器案例，系统阐述并行计算中的**负载均衡技术谱系**（静态、半静态、动态分配、粒度权衡、长任务优先调度与分布式工作队列），并深入剖析并行编程语言 **Cilk Plus** 的 **Fork-Join 抽象**及其**局部性感知的工作窃取（Work-Stealing）调度器**底层实现。

---

## 1. 高性能并行编程的核心目标与首要准则

### 1.1 今日议程（Slides 1–2）

本讲包含三个主要部分：

1. 回顾并收尾第 4 讲中关于 SPMD 网格求解器（grid solver）应用的讨论；
2. 讲解基本的**工作负载均衡（workload balancing）**技术；
3. 深入剖析并行编程系统 **Cilk** 的工作调度器（work scheduler）实现原理。

### 1.2 相互制约的三大性能目标（Slides 3–4）

并行程序的性能优化本质上是一个不断迭代、精细权衡**分解（decomposition）**、**分配（assignment）**与**编排（orchestration）**决策的过程。在这一优化空间中，存在三个彼此相互制约的核心目标：

- **均衡工作负载（Balance workload）**：将计算任务均匀映射到所有可用的硬件执行资源上，避免核心空转；
- **减少通信（Reduce communication）**：降低处理器间的数据搬运与同步等待，避免流水线停顿（stalls）；
- **降低额外开销（Reduce extra work / overhead）**：削减为了暴露并行度、管理任务分配、降低通信而引入的额外计算与同步成本。

> **高性能编程第一准则（TIP #1）**：永远先实现**最简单的方案**，然后通过**实测性能**来判断是否真的需要更复杂的优化。

---

## 2. 负载均衡与任务分配策略谱系

### 2.1 负载均衡与 Amdahl 定律视角（Slide 5）

在理想执行状态下，所有处理器在整个程序运行期间始终保持计算状态——它们同时开工，并在同一时刻完成各自分配到的那部分工作。

然而，即便是**很小程度的负载不均**，也会对程序所能达到的最大加速比施加极强的上界约束。考虑一个运行在 4 个处理器（$P_1, P_2, P_3, P_4$）上的并行程序：

- 假设 $P_1, P_2, P_3$ 各自承担 1 份工作量，而 $P_4$ 承担了 **2 倍**于其他处理器的工作量；
- $P_4$ 的执行耗时将是其余处理器的 2 倍，导致整个并行程序总运行时间中有 **50%** 退化为仅 $P_4$ 单独运行的串行尾段；
- 从总工作量占比来看，这段无法被并行分摊的额外工作约占整个程序总工作量的 $1/5$，即对应第 4 讲 Amdahl 定律公式中的串行比例 $S = 0.2$。

### 2.2 静态分配（Static Assignment）（Slides 6–9）

**静态分配**指的是：工作到线程的映射规则**不依赖程序运行时的动态行为**。需要特别注意，“静态”并不意味着分配必须在**编译期**写死——只要分配方案在工作总量和工作线程数已知时即可确定（例如依赖输入数据规模、线程数等运行时参数），就称为静态分配。

以编程作业 1 的程序 1（PA1 Program 1，Mandelbrot 图像计算）为例，程序需要为每个线程分配等量的网格单元。学生在该实验中探索了多种不同的静态映射方式，例如：

- **连续分块（Contiguous / Blocked）静态分配**：将图像按连续水平条带均分给 `T0`、`T1`、`T2`、`T3`；
- **交错分块（Interleaved / Cyclic）静态分配**：将图像划分为更细的条带或单行，按 `T0, T1, T2, T3, T0, T1, T2, T3, ...` 循环交错分配给各线程。

**静态分配的核心优势**：实现极其简单，分配过程在运行时几乎**零开销**（在上述网格示例中，实现分配的额外工作仅仅是几条数组下标算术指令）。

**静态分配的适用条件**：

1. **任务数量与单个任务开销（执行时间）完全可预测**，程序员可以提前规划出均衡的分配方案。最简单的情形是预先已知所有任务具有相同开销（Slide 7）：例如共有 12 个等开销任务，直接静态分配给 4 个处理器，每个处理器固定执行 3 个任务即可实现完美均衡。
2. **任务开销不等但已知，或执行时间的统计特性可预测（例如平均开销相同）**（Slide 8）：只要将等量任务合理搭配或均匀打散分配给各个处理器，就能在总体或平均意义上取得良好的负载均衡。

![Slide 8：当任务开销不等但可预测（或统计均值可预测）时，静态分配通过给各处理器分配等量任务实现统计意义上的负载均衡](/assets/images/perfopt1_s08.png)

> **课堂思考（Slide 9，PA1 Program 1）**：在编程作业 1 的程序 1（Mandelbrot 集合渲染）中，不同像素的迭代次数差异极大，为什么静态分配（特别是按行/细条带交错的静态分配）仍然能够给出性能非常优秀的解？
>
> **要点**：尽管单个像素和不同区域的开销极不均匀，但图像中相邻行的计算负载具有极强的空间相关性。采用按行交错（interleaved）的静态分配后，每个线程都均匀分摊到高开销区域和低开销区域的近似相同份额，各线程累计执行时间的统计期望高度一致，同时保持了静态分配近乎零开销的优势。

### 2.3 半静态分配（“Semi-static” Assignment）（Slide 10）

当任务开销无法在整个程序生命周期内保持恒定，但在**近期未来（near-term future）内可预测**时，可采用**半静态分配**。其核心思想是：**近期历史是近期未来的良好预测器**。

具体做法是：应用程序周期性地对自身执行情况进行性能剖析（profiling），并据此重新调整工作分配；在相邻两次重调整的时间间隔内，分配方案保持“静态”不变。两个典型应用包括：

- **自适应网格（Adaptive Mesh）**：随着物体运动或绕流流场发生变化，计算网格会动态局部加密或粗化，但变化相对缓慢。系统只需定期将网格单元（图中不同颜色区域表示分配给不同处理器的网格子区）重新分区，即可在绝大多数时间步内享受零开销的静态执行。
- **粒子模拟（Particle Simulation）**：在物理模拟过程中，粒子会随时间在空间中移动。系统周期性地将越界粒子重新分配给对应的 worker 线程——只要粒子运动速度较慢，重分配的频率就无需很高。

### 2.4 动态分配（Dynamic Assignment）与共享工作队列（Slides 11–13）

当单个任务的执行时间**未知或不可预测**，或者**任务总数本身在运行时动态变化**时，程序必须在运行时动态决定任务分配，以确保负载均匀。

以对长度为 $N = 1024$ 的数组进行素性测试（`test_primality`）为例，不同整数的素性检测耗时差异极大且难以提前预知。下面对比串行实现与基于共享计数器的 SPMD 动态分配并行实现（Slide 11）：

```cpp
// Sequential program (independent loop iterations)
int N = 1024;
int* x = new int[N];
bool* prime = new bool[N];
// assume elements of x initialized here
for (int i=0; i<N; i++)
{
    // unknown execution time
    is_prime[i] = test_primality(x[i]);
}
```

```cpp
// Parallel program (SPMD execution by multiple threads)
int N = 1024;

// assume allocations are only executed by 1 thread
int* x = new int[N];
bool* is_prime = new bool[N];
// assume elements of x are initialized here
LOCK counter_lock;
int counter = 0;    // shared variable
while (1) {
  int i;
  lock(counter_lock);
  i = counter++;
  unlock(counter_lock);
  if (i >= N)
     break;
  is_prime[i] = test_primality(x[i]);
}
```

（注：在硬件支持原子指令的平台上，上述临界区 `lock / i = counter++ / unlock` 可直接替换为无锁原子操作 `atomic_incr(counter);`；原幻灯片串行代码中数组声明为 `prime` 而循环体内写作 `is_prime`，此处忠实保留原讲义写法。）

将上述思想推广至更通用的形态，即**基于共享工作队列（Shared Work Queue）的动态分配**（Slide 12）：

- 系统中维护一个全局共享工作队列，存放待处理的子问题（亦称为“tasks”或“work”；此处暂且假设各任务相互独立）；
- 各个工作线程（`T1`, `T2`, `T3`, `T4`）不断从共享工作队列中**拉取（pull）**任务执行；
- 若在执行过程中生成了新的子问题，工作线程将其**推入（push）**共享工作队列供所有线程消费。

> **课堂思考（Slide 13，PA1 Program 3）**：在编程作业 1 的程序 3（使用 ISPC task 并行化 Mandelbrot）中，为什么将问题划分为远多于 CPU 核心数的大量 ISPC task 能够显著提升性能？
>
> **要点**：ISPC 运行时底层维护着工作线程池与动态任务队列。将图像拆分成大量细粒度 ISPC task 后，先完成低耗时区域的线程会自动从队列中领取新的高耗时区域任务，实现了高效的动态负载均衡，消除了粗粒度分配下的尾部长尾等待。

---

## 3. 任务粒度权衡、智能调度与分布式队列

### 3.1 什么构成一个工作单元？粒度权衡（Slides 14–16）

回顾前文基于共享计数器的素性检测并行代码（Slide 14）：

```cpp
const int N = 1024;
// assume allocations are only executed by 1 thread
float* x = new float[N];
bool* prime = new bool[N];
// assume elements of x are initialized here
LOCK counter_lock;
int counter = 0;
while (1) {
  int i;
  lock(counter_lock);
  i = counter++;
  unlock(counter_lock);
  if (i >= N)
     break;
  is_prime[i] = test_primality(x[i]);
}
```

这种实现采用的是**细粒度划分（Fine granularity partitioning）**：1 个“任务”仅包含 1 个数组元素。

- **优势**：大量细小任务通常能够带来极佳的负载均衡；
- **潜在性能隐患**：**高同步开销（在临界区发生串行化）**。线程在临界区（`lock / counter++ / unlock`）中花费的时间，是原始串行程序中根本不存在的额外开销，并且这部分时间属于**严格串行执行**（回顾 Amdahl 定律，串行临界区会直接压低加速比上限）。

那么，**这到底是不是一个严重问题（So... IS IT a problem?）**？答案取决于**临界区耗时**与**单个任务执行耗时（Time in task 0）**的相对比例：如果单个任务极其耗时，临界区开销可以忽略不计；如果单个任务极短，临界区争用将彻底扼杀并行加速。

当临界区开销过高时，可以直接**增大任务粒度（Increasing task granularity）**（Slide 15），使每个“任务”批量领取 `GRANULARITY`（例如 10）个元素：

```cpp
const int N = 1024;
const int GRANULARITY = 10;
// assume allocations are only executed by 1 thread
float* x = new float[N];
bool* prime = new bool[N];
// assume elements of x are initialized here
LOCK counter_lock;
int counter = 0;
while (1) {
  int i;
  lock(counter_lock);
  i = counter;
  counter += GRANULARITY;
  unlock(counter_lock);
  if (i >= N)
     break;
  int end = min(i + GRANULARITY, N);
  for (int j=i; j<end; j++)
     is_prime[i] = test_primality(x[i]);
}
```

（注：原幻灯片第 15 页内层循环保留写作 `is_prime[i] = test_primality(x[i]);`，实际工程实现中下标应为循环变量 `j` 且目标数组与声明名保持一致。）

通过这种**粗粒度划分（Coarse granularity partitioning，1 task = 10 elements）**，进入临界区的次数直接减少为原来的 $1/10$，同步开销相对于任务计算时间的比例大幅下降。

总结**任务大小（Task Size）的选择权衡**（Slide 16）：

- 希望**任务数远多于处理器数**：大量小任务有助于通过动态分配获得良好的负载均衡 $\Longrightarrow$ **倾向于小粒度**；
- 希望**任务数尽可能少**：以最小化任务分配、调度与同步的管理开销 $\Longrightarrow$ **倾向于大粒度**；
- **理想粒度取决于多方面因素**：这是贯穿 CS149 全课的核心主题——**必须充分了解你的工作负载特征，以及你所运行的底层硬件机器**。（注：这里的“task”泛指任意粒度的工作单元，并非特指 ISPC task。）

### 3.2 更聪明的任务调度：长任务优先（Slides 17–19）

即便采用了基于共享工作队列的动态调度，任务的入队与出队顺序同样会对最终执行时间产生巨大影响。考虑下图中包含 16 个任务的队列：前 15 个任务耗时较短，而最右侧的第 16 个任务耗时极长。

![Slide 17：共享工作队列中的 16 个任务，最右侧存在一个极长任务；若按从左到右顺序动态分配，将引发严重尾部长尾不均](/assets/images/perfopt1_s17.png)

如果调度器严格按照从左到右的顺序分配任务，把最长任务留到最后才执行（Slide 18），就会出现典型的**“长杆（long pole）”负载不均**：当 $P_1, P_2, P_3$ 都已经完成各自任务并进入空闲等待时，$P_4$ 才刚刚开始执行那个超长任务，导致后半段绝大多数处理器白白空转。

面对此类问题，主要有两种解决思路：

1. **进一步细分工作（Slide 18）**：将工作划分为更多、更小的任务，期望将“长杆”相对于总体执行时间的占比缩短。但该方案存在两个局限：可能抬高同步开销；且该超长任务本身可能是本质串行的、根本无法再拆分。
2. **更聪明的调度——长任务优先（Schedule long tasks first，Slide 19）**：优先将耗时最长的任务派发出去，以削减计算末尾的空闲余量（“slop”）。执行超长任务的线程虽然完成的任务个数更少，但其累计总工作量与其他执行多个短任务的线程基本持平，4 个处理器几乎同时结束。该方案的前提是对工作负载开销具备一定的先验知识（可预测性）。

### 3.3 分布式工作队列与任务依赖（Slides 20–22）

当核数增多时，所有工作线程争用单一全局工作队列会导致严重的锁与缓存行同步瓶颈。**分布式工作队列（Distributed Queues）**（Slide 20）是解决中心队列争用的标准架构：

- 系统中维护一组工作队列（通常每个工作线程 `T1`–`T4` 各自独占一个本地队列）；
- 工作线程优先从**自己的**工作队列拉取任务，也将新产生的子问题推入**自己的**工作队列；
- 只有当本地工作队列为空时，空闲线程才会去其他线程的队列中**窃取（STEAL）**工作。

此外，任务队列中的工作**不必彼此完全独立**（Slide 21）。现代任务调度系统支持应用显式声明任务之间的**依赖关系（dependencies）**：在某个任务的所有前置依赖全部完成之前，调度器不会将其分派给工作线程执行。工作线程可以随时向任务系统提交带有可选显式依赖的新任务：

```cpp
foo_handle = enqueue_task(foo);              // enqueue task foo (independent of all prior tasks)
bar_handle = enqueue_task(bar, foo_handle);  // enqueue task bar, cannot run until foo is complete
```

### 3.4 上半讲小结（Slide 22）

- **核心挑战**：在极低代价下实现良好的负载均衡——既要让所有处理器始终忙碌（避免资源闲置），又要最小化调度逻辑的计算开销与同步通信开销；
- **静态 vs 动态并非非此即彼的二元对立，而是一个连续决策谱系**：应尽可能充分利用关于工作负载的先验知识来降低不均衡与任务管理开销；在极端情形下，如果系统对工作负载的一切信息完全已知，就应当采用纯静态分配。

---

## 4. Fork-Join 并行模式与 Cilk Plus 编程模型

### 4.1 常见并行编程模式回顾（Slides 23–25）

在深入 Fork-Join 调度之前，先回顾两种常见的并行编程模式：

1. **数据并行（Data Parallelism，Slide 24）**：对大量数据元素施加相同的操作序列。不同编程系统提供了丰富的表达形式：

```cpp
// openMP parallel for
#pragma omp parallel for
for (int i=0; i<N; i++) {
   B[i] = foo(A[i]);
}

// ISPC foreach
foreach (i=0 ... N) {
   B[i] = foo(A[i]);
}

// ISPC bulk task launch
launch[numTasks] myFooTask(A, B);

// using higher-order function 'map'
map(foo, A, B);

// bulk CUDA thread launch (GPU programming, in a future lecture)
foo<<<numBlocks, threadsPerBlock>>>(A, B);
```

2. **使用线程显式管理并行（Slide 25）**：为每个硬件执行单元（或所需并发度）手动创建一个线程。以下为使用 C++ `std::thread` 的典型写法：

```cpp
float* A;
float* B;
// initialize arrays A and B here
void myFunction(float* A, float* B) { ... }
std::thread thread[NUM_HW_EXEC_CONTEXTS];
for (int i=0; i<NUM_HW_EXEC_CONTEXTS; i++) {
  thread[i] = std::thread(myFunction, A, B);
}
for (int i=0; i<num_cores; i++) {
  thread[i].join();
}
```

### 4.2 分治算法与 Fork-Join 抽象（Slides 26–30）

考虑经典的分治算法（divide-and-conquer）——快速排序（Slide 26）：

```cpp
// sort elements from 'begin' up to (but not including) 'end'
void quick_sort(int* begin, int* end) {
  if (begin >= end-1)
    return;
  else {
     // choose partition key and partition elements
     // by key, return position of key as `middle`
     int* middle = partition(begin, end);
     quick_sort(begin, middle);
     quick_sort(middle+1, last);
  }
}
```

在 `partition` 完成后，对左半区间 `quick_sort(begin, middle)` 与右半区间 `quick_sort(middle+1, last)` 的递归排序是**完全独立的并行工作**，整个执行过程形成一棵树状依赖图。

**Fork-Join 模式**是表达分治算法中天然独立并行的理想抽象（Slide 27）。本讲的代码示例采用 **Cilk Plus**——一种最初由 MIT 开发、现已作为开放标准被 GCC 与 Intel ICC 支持的 C++ 语言扩展。它引入两个核心原语：

- **`cilk_spawn foo(args);`**（即 **fork**，创建新的逻辑控制流）：调用 `foo`，但与普通函数调用不同，调用者（caller）**可以**与 `foo` 的执行异步并发地继续往下执行。
- **`cilk_sync;`**（即 **join**，汇合同步）：阻塞直到当前函数内所有通过 `cilk_spawn` 派生的调用全部执行完毕后才返回。
- **隐式同步规则**：每个包含 `cilk_spawn` 的函数在函数末尾都带有一个**隐式的 `cilk_sync`**。这意味着一旦某个 Cilk 函数返回，与该函数关联的所有派生工作必然已经全部完成。

对比普通 C 语言的调用-返回语义（Slide 28）：在如下函数中，控制流先执行 `part A`，随后转移进入 `foo()`，待 `foo()` 返回后再调用 `bar()`，待 `bar()` 返回后才继续执行 `part B`：

```cpp
void my_func() {
  // calling function (part A)
  foo();
  bar();
  // calling function (part B)
}
```

而在 Cilk Plus 中（Slide 29），可以通过极少的关键字清晰标注可并行的任务图：

```cpp
// 示例 1：foo() 与 bar() 可以并行执行
cilk_spawn foo();
bar();
cilk_sync;

// 示例 2：foo() 与 bar() 可以并行执行
// 与示例 1 暴露的独立工作量完全相同，但由于多了一次 spawn，运行时开销可能更高
cilk_spawn foo();
cilk_spawn bar();
cilk_sync;

// 示例 3：foo、bar、fizz、buzz 四者均可并行执行
cilk_spawn foo();
cilk_spawn bar();
cilk_spawn fizz();
buzz();
cilk_sync;
```

这里必须严格区分**抽象（Abstraction）与实现（Implementation）**（Slide 30）：

- `cilk_spawn` 抽象**并不规定**被派生的调用究竟在何时、由哪个线程调度执行；它仅仅声明该调用**可以**与调用者（以及调用者派生的其他调用）并发执行。
- **关键问题**：如果某个 Cilk 实现把 `cilk_spawn foo()` 完全等同于普通的串行函数调用 `foo()` 来执行，该实现是否是**正确的**？答案是**完全正确**（满足串行语义等价性，只是没有获得并行加速）。
- 与之相对，`cilk_sync` 确实对调度器施加了硬性语义约束：所有被派生的调用**必须**在 `cilk_sync` 返回之前全部完成。

### 4.3 Cilk Plus 并行快排与并行松弛度（Slides 31–32）

将 `cilk_spawn` 引入快速排序，并结合粒度截断阈值 `PARALLEL_CUTOFF`，即可得到高效的 Cilk Plus 并行快速排序实现（Slide 31）：

```cpp
void quick_sort(int* begin, int* end) {
  if (begin >= end - PARALLEL_CUTOFF)
    std::sort(begin, end);
  else {
     int* middle = partition(begin, end);
     cilk_spawn quick_sort(begin, middle);
     quick_sort(middle+1, last);
  }
}
```

当子区间长度小于 `PARALLEL_CUTOFF` 时，直接回退到串行 `std::sort`——因为在极小问题规模下，`cilk_spawn` 的调度开销将压倒潜在的并行收益。

![Slide 31：Cilk Plus 并行快速排序代码（含 PARALLEL_CUTOFF 串行截断阈值）及其递归分治与隐式同步 DAG 示意图](/assets/images/perfopt1_s31.png)

编写高质量 Fork-Join 程序的工程经验法则（Slide 32）：

- 核心思想：使用 `cilk_spawn` 向运行时系统充分暴露独立工作（潜在并行度）；
- 独立工作量**至少**要达到机器的并行执行能力，才能填满所有处理核心；
- 独立工作量应当**多于**机器的并行执行能力，以便调度器能够把任务均衡铺满各个核心；
- **并行松弛度（Parallel Slack）**：定义为程序暴露的独立工作量与机器并行执行能力之比，在工程实践中 **$\approx 8$** 通常是一个非常理想的经验比值；
- 但也**不可暴露过多细碎的独立工作**——过大的松弛度意味着单任务粒度过小，管理细粒度任务的额外开销会显著拖慢程序。

---

## 5. Cilk Plus 工作窃取调度器底层机制

### 5.1 为何不能为每次 Spawn 创建一个操作系统线程？（Slides 33–34）

考虑一种最朴素的 Fork-Join 调度器实现：每遇到一次 `cilk_spawn` 就调用 `pthread_create` 启动一个新的操作系统线程，在 `cilk_sync` 处调用对应的 `pthread_join`。这种做法会引发四个严重的性能问题（Slide 33）：

1. **重量级派生开销**：操作系统线程创建的开销极高；
2. **过度订阅（Oversubscription）**：并发活跃线程数远超物理处理器核心数；
3. **上下文切换开销**：操作系统频繁调度切换带来大量内核态与寄存器保存恢复开销；
4. **缓存局部性恶化**：同时展开的大量线程导致内存工作集（working set）远超实际需要，缓存命中率骤降。

为此，Cilk Plus 运行时采用**固定规模的工作线程池（Pool of Worker Threads）**（Slide 34）：

- 概念上可认为程序启动时即创建好全部工作线程（实际实现中，Cilk 与 ISPC 任务运行时通常采用惰性初始化，在首次遇到 `cilk_spawn` 时才创建线程池）；
- 工作线程的数量**严格等于机器的硬件执行上下文数**（例如：一台支持 Hyper-Threading 超线程的四核笔记本对应 8 个工作线程 `Thread 0` – `Thread 7`）。

每个工作线程运行一个简洁的事件循环：

```cpp
while (work_exists()) {
   work = get_new_work();
   work.run();
}
```

### 5.2 每线程私有工作队列与窃取流程（Slides 35–40）

回到最基础的代码片段（Slide 35）：

```cpp
cilk_spawn foo();
bar();
cilk_sync;
```

在执行到 `cilk_spawn foo()` 这一时刻，程序分化为两部分：被派生的子任务 **`foo()`（spawned child）**，以及调用函数中剩余的后续执行部分 **`bar()`（continuation，延续）**。调度器面临的核心分配问题是：应该由哪个线程执行 `foo()`，哪个线程执行 `bar()`？

- **先看串行视角（Slide 36）**：采用常规函数调用先执行 `foo()`，从 `foo()` 返回后再执行 `bar()`；此时延续 `bar()` 隐式地记录在当前线程的调用栈中。但如果在 `Thread 0` 执行 `foo()` 期间，`Thread 1` 恰好处于空闲状态，`Thread 1` 完全可以并发接手执行 `bar()`！
- **Cilk 的工作队列与窃取机制（Slides 37–40）**：
  1. 每个工作线程各自维护一个**本地工作队列（per-thread work queue）**，存放“待完成的工作”。遇到 `cilk_spawn foo()` 时，`Thread 0` 将延续 `bar()` 放入自己的工作队列，同时立刻着手执行 `foo()`（Slide 37）；
  2. 当 `Thread 1` 变为空闲（即其本地工作队列为空）时，它去查看忙碌线程（`Thread 0`）的工作队列寻找可做的工作（Slide 38）；
  3. `Thread 1` 将 `bar()` 从 `Thread 0` 的队列**窃取（move / steal）**到自己的工作队列中（Slide 39）；
  4. `Thread 1` 立即恢复并开始执行 `bar()`，与 `Thread 0` 上正在运行的 `foo()` 真正实现并行（Slide 40）。

### 5.3 Continuation Stealing（先运行子任务）vs Child Stealing（先运行延续）（Slides 41–44）

在遇到 `cilk_spawn foo(); bar();` 时，调用线程在策略上有两种截然相反的选择（Slide 41）：

- **先运行子任务（Run child first / Continuation Stealing，延续窃取）**：当前线程立刻执行子任务 `foo()`，将**延续 `bar()`** 放入队列供其他线程窃取；
- **先运行延续（Run continuation first / Child Stealing，子任务窃取）**：当前线程继续执行延续 `bar()`，将**子任务 `foo()`** 放入队列供其他线程窃取。

两者孰优孰劣？让我们用如下循环派生代码进行对比检验（Slides 42–44）：

```cpp
for (int i=0; i<N; i++) {
  cilk_spawn foo(i);
}
cilk_sync;
```

**策略 A：先运行延续（Child Stealing，Slide 42）**

- 调用线程在执行任何一个 `foo(i)` 之前，就先跑完了整个 `for` 循环，把全部 $N$ 次迭代对应的 `foo(0), foo(1), ..., foo(N-1)` 统统压入了工作队列；
- 这等价于对调用图进行**广度优先遍历（BFS）**，需要高达 **$O(N)$ 的额外空间**来存放已派生但尚未执行的任务（达到最大空间占用）；
- 即便全程没有发生任何窃取，程序的实际执行顺序也与去掉 `cilk_spawn` 后的原始串行程序大相径庭。

**策略 B：先运行子任务（Continuation Stealing，Slides 43–44）**

- `Thread 0` 遇到 `i=0` 的 `cilk_spawn foo(0)` 时，仅在工作队列中放入**唯一一个**可窃取项：`cont: i=1`（代表剩余所有循环迭代的延续），然后立刻执行 `foo(0)`；
- 若未发生任何窃取，`Thread 0` 完成 `foo(0)` 后弹出 `cont: i=1`，再将更新后的 `cont: i=2` 入队并执行 `foo(1)`。整个执行顺序与移除 `cilk_spawn` 后的串行程序**完全一致**，等价于对调用图的**深度优先遍历（DFS）**；
- 若在 `Thread 0` 执行 `foo(0)` 期间，`Thread 1` 窃取了 `cont: i=1`，则 `Thread 1` 会立即将 `cont: i=2` 放入自己的队列，并开始执行 `foo(1)`；
- **空间界保障（Space Bound）**：可以严格证明，在延续窃取策略下，包含 $T$ 个工作线程的系统所需的总工作队列/栈存储空间，**绝不会超过单线程串行执行所需栈空间的 $T$ 倍**。

因此，Cilk 运行时坚定采用 **Run child first（Continuation Stealing）** 策略。

### 5.4 双端队列（Deque）与窃取端选择（Slides 45–49）

现在考虑一个包含 200 个元素的 Cilk Plus 并行快速排序实例（Slides 45–48）：

```cpp
void quick_sort(int* begin, int* end) {
  if (begin >= end - PARALLEL_CUTOFF)
    std::sort(begin, end);
  else {
     int* middle = partition(begin, end);
     cilk_spawn quick_sort(begin, middle);
     quick_sort(middle+1, last);
  }
}
```

假设 `Thread 0` 沿着左分支不断递归向下执行，此时它正在处理子区间 `0-25`，而其本地工作队列中自顶向下依次存放着三个延续：

- 队列顶部（head / top）：`cont: 101-200`（最早入队、规模最大）
- 队列中部：`cont: 51-100`
- 队列底部（tail / bottom）：`cont: 26-50`（最新入队、规模最小）

问题随之而来：**其他空闲线程应当从队列的顶部还是底部窃取工作？**

Cilk 的答案是将每个工作线程的本地队列实现为**双端队列（Deque，Double-Ended Queue）**（Slides 46–48）：

- **本地线程（Local thread）**：始终在队列的**尾部 / 底部（tail / bottom）**进行压栈（push）和弹栈（pop）（即 LIFO 后进先出）；
- **远端窃取线程（Remote threads）**：始终从队列的**头部 / 顶部（head / top）**进行窃取（steal）（即 FIFO 先进先出）。

按照这一规则逐步演进（Slides 46–48）：

1. `Thread 1` 从 `Thread 0` 的队列顶部窃取最大块 `cont: 101-200`；随后 `Thread 2` 从 `Thread 0` 新的队列顶部窃取次大块 `cont: 51-100`；
2. 三个线程随即在彼此互不重叠的区间上各自深度优先展开：
   - `Thread 0` 继续细分左区间至 `0-12`，其本地队列底部依次保留 `cont: 26-50`、`cont: 13-25`；
   - `Thread 1` 将 `101-200` 一路细分至 `101-113`，其本地队列自顶向下存放 `cont: 151-200`、`cont: 126-150`、`cont: 114-125`；
   - `Thread 2` 将 `51-100` 细分至 `51-63`，其本地队列自顶向下存放 `cont: 76-100`、`cont: 64-75`。

关于**受害者选择（Choice of Victim）与顶部窃取的三大优势**（Slide 49）：

- **随机选择受害者**：空闲线程**随机挑选**一个其他线程尝试窃取；
- **从双端队列顶部窃取的三大核心优势**：
  1. **窃取最大块的工作量**：队列顶部的延续对应递归树最浅层的最大子树，一次窃取即可让窃取者获得大量可持续细分的本地工作，从而大幅降低全局窃取频率；
  2. **最大化每个线程的数据局部性**：与“先运行子任务”相结合，本地线程始终以 LIFO 顺序处理刚刚访问过的相邻内存区间（热缓存行），而窃取者拿走的是远离当前工作集的独立大块数据；
  3. **最小化队列访问争用**：本地线程操作尾部（bottom），窃取线程操作头部（top），绝大多数时间双方根本不会争用同一元素，并且存在高效的**无锁（lock-free）双端队列**实现。

### 5.5 调度器偏好分治并行工作生成（Slide 50）

“先运行子任务”的工作窃取调度器天生预期程序以**分治（divide-and-conquer）**方式生成并行工作。对比以下两段语义等价的 Cilk Plus 代码：

```cpp
// 左侧写法：串行循环逐个 spawn
for (int i=0; i<N; i++) {
  cilk_spawn foo(i);
}
cilk_sync;
```

```cpp
// 右侧写法：递归二分分治生成并行工作
void recursive_for(int start, int end) {
  while (start <= end - GRANULARITY) {
    int mid = (end - start) / 2;
    cilk_spawn recursive_for(start, mid);
    start = mid;
  }
  for (int i=start; i<end; i++)
     foo(i);
}
recursive_for(0, N);
```

（注：原幻灯片第 50 页右侧代码中第 3 行为 `int mid = (end - start) / 2;`，在实际编程中计算区间中点应写作 `int mid = start + (end - start) / 2;` 以保证 `start > 0` 时区间划分正确；此处完整保留原讲义代码供对照。）

![Slide 50：线性 for 循环 spawn（左）仅能串行逐一产生任务，而二分递归 recursive_for（右）能够并行生成工作，从而以指数速率迅速填满并行机器](/assets/images/perfopt1_s50.png)

左侧代码中，每次窃取只能让窃取者剥离出剩余循环的一条串行链，任务派生本身是串行的；而右侧 `recursive_for` 借助二分递归将区间 $(0, N)$ 不断一分为二，窃取者偷走半个区间后自身也能立即继续并行派生，从而以极快速度填满整台多核机器。

---

## 6. `cilk_sync` 的同步实现与贪心连接调度

### 6.1 无窃取情形 vs 发生窃取情形（Slides 51–61）

考虑如下包含显式同步点的代码（Slide 51）：

```cpp
for (int i=0; i<10; i++) {
  cilk_spawn foo(i);
}
cilk_sync;
bar();
```

当循环接近尾声时，系统中的多个线程可能分别正在执行不同的迭代（例如 `Thread 0` 在跑 `foo(9)` 且其队列中有 `cont: i=10`，`Thread 1` 在跑 `foo(7)`，`Thread 2` 在跑 `foo(8)`，`Thread 3` 在跑 `foo(6)`）。运行时究竟如何精准判断所有 `foo(0)..foo(9)` 都已结束，并决定由哪个线程执行 `cilk_sync` 之后的 `bar()`？

Cilk 将包含同一组 `cilk_spawn` 与对应 `cilk_sync` 的作用域标记为一个**同步块（例如 `block id: A`）**，分两种情况处理：

#### 情况 1：未发生窃取（No Stealing Case，Slide 52）

如果 `block A` 中的延续自始至终**从未被其他线程窃取**，那么当 `Thread 0` 执行完 `foo(9)` 并从本地队列弹出 `cont: i=10 (id=A)` 到达 `cilk_sync` 时，此前所有派生调用早已在本线程栈上按序执行完毕。此时 `cilk_sync` 无需任何同步动作，直接退化为空操作（**no-op**）。

#### 情况 2：发生窃取（Stealing Case，Slides 53–61）

下面完整追踪一旦发生窃取后的 9 步状态演进：

1. **初始状态（Slide 53）**：`Thread 0` 进入 `block A`，将 `cont: i=0 (id=A)` 推入本地工作队列，并开始执行 `foo(0), id=A`。
2. **首次窃取与描述符创建（Slide 54）**：空闲线程 `Thread 1` 从 `Thread 0` 的队列中窃取了 `cont: i=0, id=A`。此时运行时执行两项关键记账操作：
   - 在 `Thread 0` 队列原位置留下一个 `STOLEN (id=A)` 标记；
   - 为 `block A` 动态创建一个**描述符（Descriptor）**，追踪该块内尚未结清的派生总数（`spawn`）与已完成数（`done`）。此时描述符初始化为 **`id=A | spawn: 1, done: 0`**（这 1 个在途派生对应 `Thread 0` 正在运行的 `foo(0)`，因为延续所有权已转移给 `Thread 1`）。
3. **窃取者继续派生（Slide 55）**：`Thread 1` 恢复延续，将新的 `cont: i=1, id=A` 推入自己的队列，开始执行 `foo(1), id=A`，并将描述符更新为 **`spawn: 2, done: 0`**。
4. **二次窃取（Slide 56）**：空闲线程 `Thread 2` 从 `Thread 1` 队列窃取 `cont: i=1, id=A`（在 `Thread 1` 队列留下 `STOLEN (id=A)`），`Thread 2` 推入 `cont: i=2, id=A` 并执行 `foo(2), id=A`，描述符更新为 **`spawn: 3, done: 0`**。
5. **率先完成子任务的线程不等待（Slide 57）**：`Thread 0` 率先完成 `foo(0)`，检查本地队列看到 `STOLEN (id=A)` 标记，于是将描述符完成计数加 1（变为 **`spawn: 3, done: 1`**）。由于 `done < spawn`，`Thread 0` **绝不阻塞等待**，而是立即变为 Idle 状态！
6. **反向窃取继续做功（Slide 58）**：变为 Idle 的 `Thread 0` 立刻寻找工作，从 `Thread 2` 队列中窃取了 `cont: i=2, id=A`（在 `Thread 2` 留下 `STOLEN (id=A)`），自己开始执行 `foo(3), id=A` 并入队 `cont: i=3, id=A`，描述符更新为 **`spawn: 4, done: 1`**。
7. **计算临近结束（Slide 59）**：经过多轮并行执行后，`Thread 0` 与 `Thread 1` 均已空闲，描述符为 **`spawn: 10, done: 9`**；仅剩 `Thread 2` 正在执行最后一个子任务 `foo(9), id=A`，其队列中保存着 `cont: i=10, id=A`。
8. **最后一个子任务完成（Slide 60）**：`Thread 2` 完成 `foo(9)`，将描述符更新为 **`spawn: 10, done: 10`**（满足 `done == spawn`）。
9. **恢复后续执行并释放描述符（Slide 61）**：作为最后一个到达汇合点的线程，`Thread 2` 负责弹出 `cont: i=10`，跨越 `cilk_sync` 继续执行 `bar()`，同时回收并释放 `block A` 的描述符。

### 6.2 贪心连接调度策略与全讲总结（Slides 62–63）

Cilk 采用的同步机制称为**贪心连接调度（Greedy Join Scheduling）**（Slide 62），具备以下关键性质：

- 所有工作线程只要无事可做就会始终尝试窃取；
- 只有当整个系统中确实再无任何可窃取工作时，线程才会真正进入空闲状态；
- **执行权迁移**：最初发起 `cilk_spawn` 的工作线程（如 `Thread 0`），**未必**是最终执行 `cilk_sync` 之后逻辑（`bar()`）的线程（上例中由最后完成任务的 `Thread 2` 接管）。

同时必须牢记 Cilk 运行时极低开销的本质来源：

- 记录窃取状态与维护同步描述符的开销，**仅仅在真正发生窃取时才会触发**；
- 由于每次窃取都从队列顶部拿走最大块的工作，窃取事件在实际运行中应当**极少发生**；
- 在绝大多数时间里，每个工作线程都只是在自己本地双端队列的尾部执行极轻量级的 `push` 与 `pop` 操作。

**全讲核心总结（Slide 63）**：

- **Fork-Join 并行**是表达分治算法的自然抽象（除本讲详述的 Cilk Plus 外，OpenMP 等众多主流并行系统均提供了类似的 fork/join 原语）；
- **Cilk Plus 运行时**通过**局部性感知的工作窃取调度器**高效实现了 `spawn / sync` 抽象：
  1. 始终**先运行被派生的子任务**（Continuation Stealing，保证栈空间有界与高缓存局部性）；
  2. 在连接点采取**贪心调度行为**（线程绝不在 join 点空等，而是立即寻找并窃取其他可用工作）。
