本精学指南面向系统工程实战，深入剖析 **Stanford CS149 Assignment 2** 背后的操作系统线程调度代价、条件变量并发协议、`O(|V| + |E|)` 异步 DAG 运行时调度器架构、硬件缓存一致性（MESI / False Sharing）瓶颈，并提供 Part A 与 Part B 的完整无竞态参考实现与 3 道高频并发调试实战题。

## 零、实验定位与并行运行时全景（Context & Learning Map）

在多核 CPU 软件栈中，应用程序很少直接手写裸 `pthread_create` / `std::thread` 来管理每一个细粒度子任务，而是在**操作系统内核线程**与**用户态并行算法**之间引入一层**任务运行时库（Task Runtime Library）**——例如 Intel TBB、OpenMP Runtime、Apache Spark Executor、PyTorch Intra-op Thread Pool 与 TensorFlow DAG Executor。

Assignment 2 的本质，就是从零构建这样一层工业级任务运行时引擎的演进全过程：

```text
  +-------------------------------------------------------------------+
  |  应用层算法（Mandelbrot / Reduction Tree / DNN 算子图 / Fan-In）    |
  +-------------------------------------------------------------------+
                                   |  ITaskSystem::run() / runAsyncWithDeps() / sync()
                                   v
  +-------------------------------------------------------------------+
  |  Assignment 2 运行时层（本实验核心）                                |
  |   Part A: 同步 Bulk Launch -> AlwaysSpawn -> Spin Pool -> Sleep   |
  |   Part B: 异步 DAG 调度器  -> Waiting Table + Ready Queue + sync  |
  +-------------------------------------------------------------------+
                                   |  std::thread / mutex / cv / atomic (futex)
                                   v
  +-------------------------------------------------------------------+
  |  OS 内核调度器 + 多核硬件（AWS c7g.4xlarge: 16 ARMv8.4 核 / MESI） |
  +-------------------------------------------------------------------+
```

四种实现在不同工作负载上的理论性能边界对比如下：

| 实现版本 | 线程创建次数（$B$ 次 Launch） | 空闲 CPU 占用 | 跨 Launch 并发 | 典型优势测试 | 典型短板测试 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `TaskSystemSerial` | $0$ | 0% | 不支持 | `super_super_light`（极细粒度零同步开销） | 所有计算密集型测试 |
| `TaskSystemParallelSpawn` | $B \times P$ | 0% | 不支持 | `mandelbrot_chunked`（$B=1$，创建开销被充分摊薄） | `math_operations_in_tight_for_loop`（$B=2000$，创建开销灾难） |
| `TaskSystemParallelThreadPoolSpinning` | $P$（一次性） | $100\%$（忙等） | 不支持 | 连续高密度 Launch（零内核休眠/唤醒延迟） | `spin_between_run_calls`（空闲线程霸占核心，抢占有效任务算力） |
| `TaskSystemParallelThreadPoolSleeping`（Part A） | $P$（一次性） | $\approx 0\%$ | 不支持 | 绝大多数同步负载（综合最优） | 单个 Launch 内任务数 $< P$ 的场景（如 `fewer_tasks` 仅 9 任务） |
| `TaskSystemParallelThreadPoolSleeping`（Part B DAG） | $P$（一次性） | $\approx 0\%$ | **支持** | `fan_in` / `reduction_tree` / `strict_diamond_deps_async` | 极长串行链且单任务极轻的图（需严控图维护与锁开销） |

---

## 一、线程创建开销 vs 持久化线程池：定量成本模型与任务分配策略

### 1.1 为什么“每次 `run()` 新建线程”会在高频 Launch 中崩溃？

在 Linux（含 AWS Graviton ARM64）上，构造一个 `std::thread` 底层会调用 `pthread_create()` 与 `clone()` 系统调用，必须完成一系列内核与内存子系统开销：

1. **内核态上下文切换**：陷入内核分配 `task_struct`、内核栈（通常 16 KB）与 PID，将其插入 CFS 调度器红黑树。
2. **用户栈与 TLS 分配**：通过 `mmap()` 分配默认 8 MB 虚拟地址空间作为线程栈并触发按需缺页中断（Page Faults），初始化线程局部存储（TLS）。
3. **跨核唤醒与结束回收**：主线程通过 IPI（核间中断）唤醒目标核心；线程退出时需清理内核态资源并通过 `futex` 唤醒 `join()` 中的主线程。

在现代 Linux 机器上，创建并 `join` 一批 $P = 16$ 个线程的单次固定开销 $T_{\text{spawn\_overhead}}(P)$ 通常在 **$150\text{–}500\ \mu\text{s}$** 量级。设某基准测试包含 $B$ 次 Bulk Task Launch、单次总计算量为 $W$，对比两种架构的理论耗时：

$$
T_{\text{AlwaysSpawn}}(B, P) \approx B \cdot \left( T_{\text{create}}(P) + \frac{W}{P} + T_{\text{join}}(P) \right)
$$

$$
T_{\text{ThreadPool}}(B, P) \approx T_{\text{create}}(P) + B \cdot \left( T_{\text{dispatch}} + \frac{W}{P} + T_{\text{barrier}} \right)
$$

代入两个极端测试即可直观解释 Writeup 问题 2 的核心现象：

- **`mandelbrot_chunked`（$B = 1$，$W/P \approx$ 数十毫秒）**：$T_{\text{create}}(16) \approx 0.3\ \text{ms}$ 仅占总耗时不到 1%，因此 `AlwaysSpawn` 与线程池性能几乎完全一致。
- **`math_operations_in_tight_for_loop`（$B = 2000$，每批仅 16 个轻量任务）**：`AlwaysSpawn` 累计创建/销毁 $2000 \times 16 = 32{,}000$ 次线程，仅线程生命周期开销就达 $2000 \times 0.3\ \text{ms} \approx 600\ \text{ms}$，彻底淹没实际计算时间；而线程池将 $T_{\text{create}}(P)$ 从乘以 $B$ 摊薄为常数 $1\times$！
- **`super_super_light`（$B = 400$，每次仅拷贝 $2^{15} \times 4\ \text{B} = 128\ \text{KB}$ 数据）**：单次 Launch 的串行耗时约 $20\ \mu\text{s}$（完全驻留在 L2 Cache 中）；即使线程池单次唤醒/同步开销仅 $15\text{–}25\ \mu\text{s}$，并行同步 + 跨核缓存失效代价也极易超过串行执行本身，因此 **Serial 版本在 `super_super_light` 上往往表现最佳**！

### 1.2 静态分配 vs 动态分配（Dynamic Atomic Claiming）

在一次包含 $N$ 个任务的 Bulk Launch 中，有两种分配策略：

- **静态分配（Static Assignment）**：线程 $t$ 固定负责区间 $[t \cdot \lceil N/P \rceil, (t+1) \cdot \lceil N/P \rceil)$ 或步长轮询 `i = t; i < N; i += P`。优点是零同步开销；**致命缺点**是一旦各任务计算量不均（如 `ping_pong_unequal`、`mandelbrot_chunked`、`math_operations_in_tight_for_loop_fewer_tasks`），慢任务会造成严重的**长尾拖累（Straggler / Load Imbalance）**，所有早完工核心只能空等。
- **动态分配（Dynamic Assignment）**：维护共享游标 `next_task_id`，空闲线程以原子自增（`fetch_add(1, std::memory_order_relaxed)`）领取下一个未执行任务。对于单任务耗时远大于一次原子 RMW（约 $10\text{–}30\ \text{ns}$）的负载，动态分配以几乎为零的代价自动实现完美负载均衡。

<div class="callout" markdown="1">
<strong>工程准则 · 严格遵守 `num_threads` 硬件并发预算（避免 Oversubscription）</strong>

在 `TaskSystemParallelSpawn` 与 `TaskSystemParallelThreadPoolSpinning` 中，调用 `run()` 的主线程本身就占用一个 OS 线程上下文。如果主线程在 `run()` 期间处于**忙等或参与计算**，则最多只应额外创建 `num_threads - 1` 个工作线程（或令工作线程数为 `std::min(num_threads, num_total_tasks) - 1`），让主线程作为 Worker 0 共同执行任务。否则在 16 核机器上运行 16 个工作线程 + 1 个忙等主线程 = 17 个活跃线程，将触发操作系统时间片抢占与上下文切换抖动！

相反，在 `TaskSystemParallelThreadPoolSleeping`（特别是 Part B）中，主线程在 `run()` / `sync()` 期间处于内核休眠态不消耗 CPU，且在 `runAsyncWithDeps()` 期间需要立即返回继续构建任务图，因此线程池应当创建足额 `num_threads` 个工作线程。
</div>

{% details 参考架构与完整实现：Part A `TaskSystemParallelSpawn` 与 `TaskSystemParallelThreadPoolSpinning` %}

#### 1. `TaskSystemParallelSpawn`（主线程协同 + 原子动态认领）

核心要点：
- 仅派生 `std::min(num_threads_, num_total_tasks) - 1` 个辅助线程，主线程亲自参与循环执行，既零浪费又杜绝超额订阅（Oversubscription）；
- 当 `num_total_tasks <= 1` 或 `num_threads_ <= 1` 时零线程创建开销。

```cpp
// tasksys.h 中为 TaskSystemParallelSpawn 添加成员：
// int num_threads_;

TaskSystemParallelSpawn::TaskSystemParallelSpawn(int num_threads)
    : ITaskSystem(num_threads), num_threads_(num_threads) {}

TaskSystemParallelSpawn::~TaskSystemParallelSpawn() {}

void TaskSystemParallelSpawn::run(IRunnable* runnable, int num_total_tasks) {
    if (num_total_tasks <= 0) return;

    int active_threads = std::min(num_threads_, num_total_tasks);
    if (active_threads <= 1) {
        for (int i = 0; i < num_total_tasks; ++i) {
            runnable->runTask(i, num_total_tasks);
        }
        return;
    }

    std::atomic<int> next_task(0);
    auto worker_fn = [&]() {
        while (true) {
            int task_id = next_task.fetch_add(1, std::memory_order_relaxed);
            if (task_id >= num_total_tasks) break;
            runnable->runTask(task_id, num_total_tasks);
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(active_threads - 1);
    for (int i = 0; i < active_threads - 1; ++i) {
        workers.emplace_back(worker_fn);
    }

    // 主线程作为第 active_threads 个执行单元共同参与动态领取
    worker_fn();

    for (auto& t : workers) {
        t.join();
    }
}
```

#### 2. `TaskSystemParallelThreadPoolSpinning`（零空闲总线风暴 + 无数据竞争设计）

**关键并发陷阱警示**：许多初版 Spinning 实现让工作线程直接无锁读取 `cur_runnable_` 指针，在 `run()` 连续两次快速调用时极易引发**跨批次数据竞争（Batch Reuse Data Race）**——慢线程还没读完上一批的 `cur_runnable_`，主线程就已经开始覆写下一批的 `cur_runnable_`！

下面给出**双层守卫（Atomic Read-Only Spin + Short Mutex Claim）**方案：
- **空闲自旋阶段**：工作线程仅只读轮询 `remaining_to_claim_.load(std::memory_order_acquire)` 与 `stop_.load(std::memory_order_acquire)`。在硬件缓存一致性协议（MESI）中，多核纯读同一缓存行全部保持在 **Shared（S）** 状态，**零总线失效流量**！
- **任务认领阶段**：只有观测到 `remaining_to_claim_ > 0` 时才获取 `mtx_`，在锁内读取 `cur_runnable_` / `cur_total_tasks_` 并递增 `next_task_`，立刻解锁后执行 `runTask()`。所有对非原子指针的读写严格受互斥锁保护，**彻底消除跨批次数据竞争**。
- **完成判定阶段**：工作线程完成任务后执行 `tasks_done_.fetch_add(1, std::memory_order_release)`，主线程自旋等待 `tasks_done_.load(std::memory_order_acquire) == num_total_tasks`。

```cpp
// tasksys.h 中为 TaskSystemParallelThreadPoolSpinning 添加成员：
// int num_threads_;
// std::vector<std::thread> workers_;
// std::mutex mtx_;
// IRunnable* cur_runnable_ = nullptr;
// int cur_total_tasks_ = 0;
// int next_task_ = 0;
// std::atomic<int> remaining_to_claim_{0};
// std::atomic<int> tasks_done_{0};
// std::atomic<bool> stop_{false};

TaskSystemParallelThreadPoolSpinning::TaskSystemParallelThreadPoolSpinning(int num_threads)
    : ITaskSystem(num_threads), num_threads_(num_threads) {
    int num_workers = std::max(0, num_threads_ - 1);
    workers_.reserve(num_workers);
    for (int i = 0; i < num_workers; ++i) {
        workers_.emplace_back([this]() {
            while (true) {
                // 纯读自旋：MESI Shared 状态，不产生总线写失效风暴
                if (remaining_to_claim_.load(std::memory_order_acquire) <= 0) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    continue;
                }

                IRunnable* runnable = nullptr;
                int task_id = -1;
                int total_tasks = 0;
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (next_task_ < cur_total_tasks_) {
                        task_id = next_task_++;
                        runnable = cur_runnable_;
                        total_tasks = cur_total_tasks_;
                        remaining_to_claim_.fetch_sub(1, std::memory_order_relaxed);
                    }
                }

                if (task_id != -1) {
                    runnable->runTask(task_id, total_tasks);
                    tasks_done_.fetch_add(1, std::memory_order_release);
                }
            }
        });
    }
}

TaskSystemParallelThreadPoolSpinning::~TaskSystemParallelThreadPoolSpinning() {
    stop_.store(true, std::memory_order_release);
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void TaskSystemParallelThreadPoolSpinning::run(IRunnable* runnable, int num_total_tasks) {
    if (num_total_tasks <= 0) return;

    {
        std::lock_guard<std::mutex> lk(mtx_);
        cur_runnable_ = runnable;
        cur_total_tasks_ = num_total_tasks;
        next_task_ = 0;
        tasks_done_.store(0, std::memory_order_relaxed);
        remaining_to_claim_.store(num_total_tasks, std::memory_order_release);
    }

    // 主线程同样参与任务认领与执行，直至全部任务完成
    while (tasks_done_.load(std::memory_order_acquire) < num_total_tasks) {
        if (remaining_to_claim_.load(std::memory_order_acquire) <= 0) {
            continue;
        }
        int task_id = -1;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (next_task_ < cur_total_tasks_) {
                task_id = next_task_++;
                remaining_to_claim_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        if (task_id != -1) {
            runnable->runTask(task_id, num_total_tasks);
            tasks_done_.fetch_add(1, std::memory_order_release);
        }
    }
}
```
{% enddetails %}

---

## 二、`std::condition_variable` 死锁与唤醒丢失全解剖（Part A Sleeping 线程池）

在 `spin_between_run_calls` 测试中，第 2 批启动仅包含 2 个重型 $\text{Fib}(40)$ 任务。若使用 Spinning 线程池，其余空闲线程将全程满载自旋，抢夺 CPU 核心、推高功耗墙甚至引发降频；而在超线程/多任务环境中会直接挤压有效线程的硬件执行槽位。`TaskSystemParallelThreadPoolSleeping` 通过条件变量让无活可干的工作线程与等待中的主线程真正释放 CPU 进入内核休眠（`FUTEX_WAIT`）。

但条件变量是整个 CS149 并发编程中**最容易写出偶发死锁（Heisenbug）**的原语。必须彻底吃透以下四大铁律：

### 2.1 唤醒丢失（Lost Wakeup）：为何修改谓词必须严格持锁？

假设某学生试图“省锁”，把共享谓词 `tasks_ready` 改为 `std::atomic<bool>`，在不持锁的情况下修改它并调用 `notify_all()`：

| 时间步 | Worker 线程（准备休眠） | Main 线程（提交新任务） | 系统状态 |
| :---: | :--- | :--- | :--- |
| $t_1$ | 获取 `mtx_` | — | Worker 持锁 |
| $t_2$ | 检查谓词：`tasks_ready == false`（准备睡眠） | — | Worker 决定进入 `wait()` |
| $t_3$ | — | **未加锁**：`tasks_ready = true` | 谓词已被修改 |
| $t_4$ | — | **未加锁**：调用 `cv.notify_all()` | 等待队列为空，**信号彻底丢弃！** |
| $t_5$ | 进入 `cv.wait(lk)`：原子释放 `mtx_` 并挂入休眠队列 | 进入 `cv_done.wait()` 等待 Worker 完成 | **永久双向死锁！** |

**根因剖析**：`cv.wait(lk)` 提供的唯一原子性保证是——**“释放互斥锁 `mtx_`”与“将当前线程挂入条件变量内核等待队列”两步不可分割**。只有当 Main 线程**同样持有 `mtx_`** 来修改共享谓词时，才在数学上排除了 $t_2 \to t_5$ 的穿插窗口：
- 要么 Main 线程在 $t_1$ 之前拿到 `mtx_`，改完谓词解锁 -> Worker 在 $t_2$ 立刻看到谓词为真，根本不睡；
- 要么 Main 线程被 `mtx_` 阻塞到 $t_5$ 之后才拿到锁 -> 此时 Worker 已经安稳躺在内核等待队列里，随后的 `notify_all()` 必然命中！

### 2.2 为什么还要在持锁时调用 `notify_one()` / `notify_all()`？

关于 `notify` 放在 `unlock` 前还是 `unlock` 后，工程上有一个极易踩坑的生命周期陷阱（**Destruction Race / Use-After-Free**）：

假设最后一个完工的 Worker 在解锁后调用 `cv_done_.notify_one()`：

```cpp
// 危险写法（析构竞态 Use-After-Free）！
{
    std::unique_lock<std::mutex> lk(mtx_);
    --tasks_remaining_;
} // <-- 解锁瞬间：若主线程遭遇虚假唤醒，看到 tasks_remaining_ == 0！
  //     主线程立刻从 run() 返回，并执行 delete task_system 销毁 cv_done_！
cv_done_.notify_one(); // <-- 访问已被析构的 cv_done_ 内存 -> Segfault / UB！
```

当 `notify_one()` / `notify_all()` 在**持有 `mtx_` 时调用**，主线程即使立刻被唤醒，也必须等待 Worker 执行完 `notify` 并释放 `mtx_` 后才能重新获取锁退出 `cv_done_.wait()`，从而**绝对保证条件变量对象在通知期间存活**。同时，现代 Linux glibc NPTL 实现了 **Wait Morphing** 优化：持锁 `notify` 不会导致被唤醒线程立刻切回用户态再因抢不到锁而再次睡眠，而是由内核直接将其从 CV 等待队列无痛转移到 Mutex 等待队列，几乎消除性能损耗。

### 2.3 虚假唤醒（Spurious Wakeup）与 `while` 谓词循环

POSIX `pthread_cond_wait` 明确允许线程在没有任何 `notify` 的情况下被唤醒（源于操作系统信号中断、多核 futex 竞争或两个线程同时唤醒后其中之一抢先领走最后一个任务）。因此，**永远不要写裸 `cv.wait(lk)`**，必须始终使用带谓词的重载形式（底层等价于 `while (!pred()) wait(lk);`）：

```cpp
cv_work_.wait(lk, [&]() {
    return stop_ || (next_task_ < cur_total_tasks_);
});
```

### 2.4 析构停机协议（Destructor Shutdown Protocol）

正确关闭休眠线程池必须严格遵循 **4 步停机协议**：
1. 获取互斥锁 `mtx_`；
2. 设置终止标志 `stop_ = true`；
3. 调用 `cv_work_.notify_all()` 唤醒所有沉睡中的工作线程；
4. **先释放互斥锁 `mtx_`**，再循环调用 `worker.join()`！（若持锁 `join`，被唤醒的 Worker 试图在 `wait()` 返回前重新获取 `mtx_`，与析构函数形成经典死锁。）

### 2.5 Part A 休眠线程池状态机全景图

```text
  ===================== Main Thread (run / dtor) =====================

   [IDLE]
     |  run(runnable, N):
     |   lock(mtx_)
     |   cur_runnable_ = runnable; cur_total_tasks_ = N;
     |   next_task_ = 0; tasks_remaining_ = N;
     |   cv_work_.notify_all()
     v
   [WAITING_DONE] -- cv_done_.wait(lk, tasks_remaining_ == 0)
     |                     ^
     | ( woken when last   |  last worker: --tasks_remaining_ == 0
     |   task finishes )   |               cv_done_.notify_one()
     v                     |
   [RETURN_TO_CALLER]      |
                           |
  ===================== Worker Threads (x num_threads) ===============

   [SLEEPING] <--- cv_work_.wait(lk, stop_ || next_task_ < cur_total_tasks_)
     |    ^
     |    +-------------------------------+ (loop back after task finishes)
     v                                    |
   (if stop_ && no task left) -> [EXIT]   |
     | (else: under mtx_)                 |
     v                                    |
   [CLAIMING]  task_id = next_task_++     |
               copy (runnable, total)     |
               unlock(mtx_)               |
     |                                    |
     v                                    |
   [EXECUTING] runnable->runTask(task_id, total)  <-- 无锁并发执行！
     |                                    |
     v                                    |
   [COMPLETING] lock(mtx_)                |
                if (--tasks_remaining_ == 0) cv_done_.notify_one()
                unlock(mtx_) -------------+
```

{% details 参考架构与完整实现：Part A `TaskSystemParallelThreadPoolSleeping` %}

```cpp
// tasksys.h 中为 TaskSystemParallelThreadPoolSleeping 添加成员：
// std::vector<std::thread> workers_;
// std::mutex mtx_;
// std::condition_variable cv_work_;
// std::condition_variable cv_done_;
// IRunnable* cur_runnable_ = nullptr;
// int cur_total_tasks_ = 0;
// int next_task_ = 0;
// int tasks_remaining_ = 0;
// bool stop_ = false;

TaskSystemParallelThreadPoolSleeping::TaskSystemParallelThreadPoolSleeping(int num_threads)
    : ITaskSystem(num_threads) {
    workers_.reserve(num_threads);
    for (int i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this]() {
            while (true) {
                IRunnable* runnable = nullptr;
                int task_id = -1;
                int total_tasks = 0;
                {
                    std::unique_lock<std::mutex> lk(mtx_);
                    cv_work_.wait(lk, [this]() {
                        return stop_ || (next_task_ < cur_total_tasks_);
                    });
                    if (stop_ && next_task_ >= cur_total_tasks_) {
                        return;
                    }
                    task_id = next_task_++;
                    runnable = cur_runnable_;
                    total_tasks = cur_total_tasks_;
                }

                // 绝对不能持锁调用 runTask！
                runnable->runTask(task_id, total_tasks);

                {
                    std::unique_lock<std::mutex> lk(mtx_);
                    if (--tasks_remaining_ == 0) {
                        // 在持锁状态下通知主线程，防止 Use-After-Free 析构竞态
                        cv_done_.notify_one();
                    }
                }
            }
        });
    }
}

TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() {
    {
        std::unique_lock<std::mutex> lk(mtx_);
        stop_ = true;
        cv_work_.notify_all();
    } // 必须先释放锁，再 join！
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void TaskSystemParallelThreadPoolSleeping::run(IRunnable* runnable, int num_total_tasks) {
    if (num_total_tasks <= 0) return;

    std::unique_lock<std::mutex> lk(mtx_);
    cur_runnable_ = runnable;
    cur_total_tasks_ = num_total_tasks;
    next_task_ = 0;
    tasks_remaining_ = num_total_tasks;

    if (num_total_tasks == 1) {
        cv_work_.notify_one();
    } else {
        cv_work_.notify_all();
    }

    // 主线程持同一把锁进入休眠，与上方状态发布原子衔接，零唤醒丢失窗口
    cv_done_.wait(lk, [this]() {
        return tasks_remaining_ == 0;
    });
}
```

**不变量（Invariant）证明**：
1. **跨批次零污染**：主线程仅在 `tasks_remaining_ == 0` 成立后才返回，此时上一批所有任务均已完成且 `next_task_ == cur_total_tasks_`，没有任何工作线程持有上一批的 `runnable` 指针或正在递减上一批的 `tasks_remaining_`。
2. **零唤醒丢失**：`run()` 从写入批次参数到调用 `cv_work_.notify_all()` 再到 `cv_done_.wait(lk)` 全程持有同一把 `mtx_`，确保工作线程和主线程之间的任何交错都不会丢失唤醒信号。
{% enddetails %}

---

## 三、Part B：异步 DAG 任务图运行时调度器架构

在 Part A 中，每次 `run()` 都是一道硬屏障（Hard Barrier）：即使 `launchB` 只有 2 个任务，16 个核心中的 14 个核心也必须干等到 `launchB` 结束才能开始 `launchC`（6 个任务）。Part B 的 `runAsyncWithDeps()` 将依赖关系显式建模为 **DAG（有向无环图）**，从而彻底释放**跨批量启动并发度（Inter-Launch Parallelism）**。

### 3.1 核心数据结构设计：$O(|V| + |E|)$ 拓扑解锁 vs $O(|V|^2)$ 暴力扫描

很多同学在 Part B 中采用“把所有等待任务丢进一个 `std::vector` 等待队列，每当一个批次完成就遍历整个等待队列检查谁的依赖全满足了”。当测试运行 `strict_graph_deps_large_async` 或 `math_operations_in_tight_for_loop_fan_in`（数百上千节点）时，这种 $O(|V|^2)$ 扫描会长时间霸占全局锁，严重拖垮吞吐。

工业级 DAG 调度器（本质上是在线并发版的 **Kahn 拓扑排序算法**）仅需以下四个轻量级结构即可达到严格最优复杂度：

1. **节点描述符 `TaskGroup`（按批次而非按单个子任务分配）**：
   - 切忌为单个 Bulk Launch 的 `num_total_tasks`（如 256 个）往队列里 `push` 256 个独立对象！应当**一个 Bulk Launch 仅对应一个 `TaskGroup` 节点**，内部记录 `next_task_id` 与 `tasks_remaining`，内存占用与入队时间复杂度瞬间从 $O(N)$ 降为 $O(1)$！
2. **全局索引表 `std::vector<std::unique_ptr<TaskGroup>> groups_`**（充当 Waiting Table 与历史完成表）：
   - 利用官方保证的顺序单调递增 `TaskID = 0, 1, 2, ...`，直接以数组下标 $O(1)$ 索引任意前置依赖 `groups_[dep_id]`，彻底省去哈希表开销。
   - **指针稳定性关键细节**：使用 `std::unique_ptr<TaskGroup>` 而非 `std::vector<TaskGroup>`！因为 `std::vector<TaskGroup>` 在扩容 `realloc` 时会搬迁元素内存地址，导致 `ready_queue_` 与正在执行的工作线程所持有的裸指针瞬间悬空（Dangling Pointer）！
3. **逆向邻接表 `dependents` + 剩余入度 `remaining_deps`**：
   - 若批次 $Y$ 依赖批次 $X$（且 $X$ 尚未完成），则 `Y->remaining_deps++` 且 `X->dependents.push_back(Y.id)`。
   - 当 $X$ 的最后一个任务完成（`--X->tasks_remaining == 0`）时，仅需沿着 `X->dependents` 遍历其直接下游，将每个下游的 `remaining_deps` 减 1；一旦某个下游 `remaining_deps == 0`，立刻推入 `ready_queue_` 并唤醒工作线程！整张 DAG 的每条边精确访问一次，总复杂度严格 $O(|V| + |E|)$。
4. **就绪队列 `std::deque<TaskGroup*> ready_queue_` 与全局零忙等 `sync()` 计数器 `unfinished_groups_`**:
   - 工作线程从 `ready_queue_.front()` 以 $O(1)$ 领取 `task_id = g->next_task_id++`；仅当 `g->next_task_id == g->num_total_tasks` 时才将 `g` 弹出 `ready_queue_`。
   - 每次提交未立即完成的批次时 `unfinished_groups_++`，每次批次彻底完工时 `unfinished_groups_--`；归零时触发 `cv_sync_.notify_all()`，实现真正零忙等的 `sync()`。

### 3.2 Part B 运行时队列与状态流转 ASCII 架构图

```text
  Caller Thread
    |
    |-- runAsyncWithDeps(runnable, N, deps)
    |       |  (under mtx_)
    |       v
    |   [创建 TaskGroup g (id = groups_.size())]
    |       |
    |       +--> 遍历去重后的 deps:
    |       |      若 !groups_[d]->completed:
    |       |         g->remaining_deps++
    |       |         groups_[d]->dependents.push_back(g->id)
    |       |
    |       +--> 分支判定:
    |              |-- g->remaining_deps > 0  ---> 停留在 Waiting 状态 (groups_[id])
    |              |                               等待前驱完成触发解锁
    |              |
    |              +-- g->remaining_deps == 0 ---> 直接推入 ready_queue_
    |                                              cv_work_.notify_one/all()
    |       |
    |       v  (立即返回 TaskID，不阻塞调用者！)
    |
    |-- sync()
            |  (under mtx_)
            v
        cv_sync_.wait(lk, unfinished_groups_ == 0)  <--- 零忙等内核休眠
                                  ^
                                  |  (当 unfinished_groups_ 归零)
                                  |
  ========================= Worker Thread Pool (x P) =========================
                                  |
      +---------------------------+----------------------------+
      |                           |                            |
      v                           |                            |
  [ready_queue_ (FIFO)]           |                            |
   front() -> g                   |                            |
   task_id = g->next_task_id++    |                            |
   若已领完 -> pop_front()         |                            |
      |                           |                            |
      v (unlock mtx_)             |                            |
  g->runnable->runTask(id, N)     |                            |
      |                           |                            |
      v (lock mtx_)               |                            |
  if (--g->tasks_remaining == 0): |                            |
      g->completed = true         |                            |
      unfinished_groups_-- -------+ (若 == 0 -> cv_sync_.notify_all())
      遍历 child in g->dependents:
          if (--child->remaining_deps == 0):
              ready_queue_.push_back(child)
              cv_work_.notify_one/all()
```

### 3.3 四个必须处理的 Part B 边界条件（Edge Cases）

1. **已完成依赖（Already-Completed Dependency）**：在 `runAsyncWithDeps()` 调用发生时，`deps` 中的某个前驱可能早在后台执行完毕。必须在**同一把互斥锁下**检查 `groups_[dep_id]->completed`，若已为 `true` 则直接忽略，切不可将其计入 `remaining_deps`！
2. **重复依赖（Duplicate TaskID in `deps`）**：若调用者传入 `deps = {A, A}` 且不做去重，`remaining_deps` 会被加两次，而 `A` 完工时如果只通知一次（或即使 push 两次但逻辑不一致），极易引发死锁或重复入队！因此当 `deps.size() > 1` 时必须去重。
3. **零任务批次（`num_total_tasks == 0`）**：若测试提交了一个 `num_total_tasks == 0` 的空批次 `B`，且下游 `C` 依赖 `B`，则 `B` 既不能直接推入 `ready_queue_` 供 Worker 执行（没有可领的 `task_id`），又必须在 `B` 自身依赖清零的瞬间级联触发完成事件去解锁 `C`！使用迭代式 `completeGroupLocked()` 可彻底消除递归栈溢出风险。
4. **`sync()` 后继续引用旧 `TaskID`**：主线程完全可能在调用一次 `sync()` 后，在下一轮 `runAsyncWithDeps()` 中把 `sync()` 之前返回的 `TaskID` 放进 `deps`。因此**不要在 `sync()` 中清空 `groups_`**，保留 `completed = true` 的记录即可 $O(1)$ 安全响应。

{% details 参考架构与完整实现：Part B `TaskSystemParallelThreadPoolSleeping`（完整 DAG 调度器） %}

```cpp
// part_b/tasksys.h 中为 TaskSystemParallelThreadPoolSleeping 添加定义：
// #include <condition_variable>
// #include <deque>
// #include <memory>
// #include <mutex>
// #include <thread>
// #include <unordered_set>
// #include <vector>
//
// struct TaskGroup {
//     TaskID id;
//     IRunnable* runnable;
//     int num_total_tasks;
//     int next_task_id;
//     int tasks_remaining;
//     int remaining_deps;
//     bool completed;
//     std::vector<TaskID> dependents;
// };
//
// class TaskSystemParallelThreadPoolSleeping : public ITaskSystem {
//   private:
//     std::vector<std::thread> workers_;
//     std::mutex mtx_;
//     std::condition_variable cv_work_;
//     std::condition_variable cv_sync_;
//     std::vector<std::unique_ptr<TaskGroup>> groups_;
//     std::deque<TaskGroup*> ready_queue_;
//     int unfinished_groups_ = 0;
//     bool stop_ = false;
//
//     void workerLoop();
//     void completeGroupLocked(TaskGroup* completed_group);
//   ...
// };

TaskSystemParallelThreadPoolSleeping::TaskSystemParallelThreadPoolSleeping(int num_threads)
    : ITaskSystem(num_threads) {
    workers_.reserve(num_threads);
    for (int i = 0; i < num_threads; ++i) {
        workers_.emplace_back(&TaskSystemParallelThreadPoolSleeping::workerLoop, this);
    }
}

TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() {
    sync();  // 防御性保证：析构前确保所有已提交异步任务均已结束
    {
        std::unique_lock<std::mutex> lk(mtx_);
        stop_ = true;
        cv_work_.notify_all();
    }
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void TaskSystemParallelThreadPoolSleeping::workerLoop() {
    while (true) {
        TaskGroup* group = nullptr;
        int task_id = -1;
        IRunnable* runnable = nullptr;
        int total_tasks = 0;

        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_work_.wait(lk, [this]() {
                return stop_ || !ready_queue_.empty();
            });
            if (stop_ && ready_queue_.empty()) {
                return;
            }

            group = ready_queue_.front();
            task_id = group->next_task_id++;
            runnable = group->runnable;
            total_tasks = group->num_total_tasks;

            if (group->next_task_id == group->num_total_tasks) {
                ready_queue_.pop_front();
            }
        }

        // 无锁并发执行任务实体
        runnable->runTask(task_id, total_tasks);

        {
            std::unique_lock<std::mutex> lk(mtx_);
            if (--group->tasks_remaining == 0) {
                completeGroupLocked(group);
            }
        }
    }
}

// 必须在持有 mtx_ 的前提下调用
void TaskSystemParallelThreadPoolSleeping::completeGroupLocked(TaskGroup* root) {
    std::deque<TaskGroup*> newly_completed;
    newly_completed.push_back(root);

    int newly_ready_tasks = 0;

    while (!newly_completed.empty()) {
        TaskGroup* g = newly_completed.front();
        newly_completed.pop_front();

        g->completed = true;
        unfinished_groups_--;

        for (TaskID child_id : g->dependents) {
            TaskGroup* child = groups_[child_id].get();
            if (--child->remaining_deps == 0) {
                if (child->num_total_tasks == 0) {
                    // 零任务节点依赖清零后瞬间完成，继续级联解锁下游
                    newly_completed.push_back(child);
                } else {
                    ready_queue_.push_back(child);
                    newly_ready_tasks += child->num_total_tasks;
                }
            }
        }
        // 释放下游依赖列表占用的辅助内存（该节点已完成，不会再被遍历）
        std::vector<TaskID>().swap(g->dependents);
    }

    if (newly_ready_tasks == 1) {
        cv_work_.notify_one();
    } else if (newly_ready_tasks > 1) {
        cv_work_.notify_all();
    }

    if (unfinished_groups_ == 0) {
        cv_sync_.notify_all();
    }
}

TaskID TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps(
    IRunnable* runnable, int num_total_tasks, const std::vector<TaskID>& deps) {
    std::unique_lock<std::mutex> lk(mtx_);

    TaskID id = static_cast<TaskID>(groups_.size());
    auto group = std::unique_ptr<TaskGroup>(new TaskGroup{
        id, runnable, num_total_tasks, 0, num_total_tasks, 0, false, {}
    });

    // 针对 deps 进行快速去重并统计尚未完成的依赖数
    if (deps.size() == 1) {
        TaskID dep_id = deps[0];
        if (!groups_[dep_id]->completed) {
            group->remaining_deps = 1;
            groups_[dep_id]->dependents.push_back(id);
        }
    } else if (deps.size() > 1) {
        std::unordered_set<TaskID> seen;
        seen.reserve(deps.size());
        for (TaskID dep_id : deps) {
            if (seen.insert(dep_id).second && !groups_[dep_id]->completed) {
                group->remaining_deps++;
                groups_[dep_id]->dependents.push_back(id);
            }
        }
    }

    TaskGroup* raw_ptr = group.get();
    groups_.push_back(std::move(group));

    if (raw_ptr->remaining_deps == 0 && num_total_tasks == 0) {
        // 无未完依赖的空批次直接标记完成
        raw_ptr->completed = true;
        return id;
    }

    unfinished_groups_++;

    if (raw_ptr->remaining_deps == 0) {
        ready_queue_.push_back(raw_ptr);
        if (num_total_tasks == 1) {
            cv_work_.notify_one();
        } else {
            cv_work_.notify_all();
        }
    }

    return id;
}

void TaskSystemParallelThreadPoolSleeping::sync() {
    std::unique_lock<std::mutex> lk(mtx_);
    cv_sync_.wait(lk, [this]() {
        return unfinished_groups_ == 0;
    });
}

void TaskSystemParallelThreadPoolSleeping::run(IRunnable* runnable, int num_total_tasks) {
    // 基于官方 Part B 规范假设：应用不会混用 run() 与未 sync 的 runAsyncWithDeps()
    runAsyncWithDeps(runnable, num_total_tasks, {});
    sync();
}
```
{% enddetails %}

---

## 四、锁争用（Lock Contention）、伪共享（False Sharing）与性能调优诊断

即便你的代码通过了全部正确性检查，要在 16 核 AWS `c7g.4xlarge` 上跑赢官方参考二进制（达到 $\text{PERF} < 1.0$），还必须直面硬件微架构层面的两大性能杀手：**锁争用（Lock Contention）**与**伪共享（False Sharing）**。

<div class="callout" markdown="1">
<strong>硬件性能深潜 · 为什么单锁热路径会毁掉 `super_super_light` 与 `math_operations_in_tight_for_loop`？</strong>

1. **锁争用与惊群效应（Thundering Herd）**：在 `super_super_light` 中，单次 `runTask()` 仅拷贝 512 个整数（$\approx 2\ \text{KB}$，在 L1/L2 Cache 中不到 300 ns）。如果 16 个核心同时被 `cv_work_.notify_all()` 唤醒去争抢同一把 `std::mutex`，每次互斥锁的内核 `futex` 仲裁和缓存行转移耗时可能高达数微秒——**同步耗时反超计算耗时 10 倍以上**！
2. **伪共享（False Sharing）与 MESI 乒乓风暴**：在 ARM Graviton3 与 x86-64 上，缓存一致性以 **64 字节 Cache Line** 为最小粒度。如果你在 `TaskSystem` 类中把 `std::atomic<int> next_task_` 和 `std::atomic<int> tasks_done_`（或者每线程状态数组 `int worker_state[16]`）紧密排布在同一个 64 字节缓存行内，Core 0 写 `next_task_` 会使 Core 1 上正在更新 `tasks_done_` 的整个 64B 缓存行强制失效（MESI 状态 `M -> I`），引发严重的总线流量与数百周期的停顿！
3. **内存对齐修复**：对高频跨核写入的独立原子变量使用 `alignas(64)` 强制隔离到不同 Cache Line，可将热点计数器的吞吐提升数倍。
</div>

点击下方交互模拟器，直观体验当两个核心高频交替写入同一 64B Cache Line 时，MESI 监听协议如何触发 `BusRdX` 失效与 Ping-Pong 通信开销：

<div data-widget="cs149-mesi-sim"></div>

### 冲刺 $\text{PERF} < 1.0$ 的五项系统级微优化清单

| 优化项 | 常见低效写法 | 高性能工程写法 | 受益最显著的基准测试 |
| :--- | :--- | :--- | :--- |
| **任务队列粒度** | 把 `num_total_tasks` 个子任务逐一 `push` 进 `std::queue<Task>` | 每批次仅存 1 个 `TaskGroup*`，按 `next_task_id++` 领取 | `recursive_fibonacci`（256 任务/批）、`fan_in` |
| **精准唤醒数量** | 无论就绪几个任务一律 `notify_all()` | 仅 1 个任务就绪时调用 `notify_one()`，避免无效唤醒其余 15 核 | `spin_between_run_calls`、`strict_diamond_deps_async` |
| **锁外构造与释放** | 在锁内频繁 `new` / 构造大型 `unordered_set` | `deps.size() <= 1` 零容器分配快路径；绝不在锁内调用 `runTask()` | `math_operations_in_tight_for_loop_async`（2000 批链式依赖） |
| **节点指针与内存复用** | `std::unordered_map<TaskID, TaskGroup>` 每次哈希寻址 | `std::vector<std::unique_ptr<TaskGroup>>` 下标 $O(1)$ 直寻 | `strict_graph_deps_large_async` |
| **Part A 原子快路径** | `Spinning` 线程池空闲时反复 `mutex.lock()` 检查队列 | 空闲时纯读 `std::atomic`（MESI Shared），有活再加锁领取 | `super_light`、`spin_between_run_calls` |

---

## 五、并发调试实战练习（3 Worked Concurrency Debugging Exercises）

下面三道调试题均提炼自 CS149 历届学生最隐蔽、最难用 `printf` 复现的真实 Bug。请先尝试自主定位故障交错时序（Interleaving），再展开参考解答核对。

{% details 调试实战 1：Part A 休眠线程池在 `super_super_light` 上约 1% 概率永久挂死 %}

**故障现象**：代码在 `mandelbrot_chunked` 上 100% 通过，但在高频循环的 `super_super_light`（400 轮）上偶尔卡死不动，CPU 占用率为 0%。

**问题代码片段**：

```cpp
// 类成员：std::atomic<int> next_task_{0}; std::atomic<int> tasks_left_{0};
//         int total_tasks_ = 0; IRunnable* runnable_ = nullptr;

void TaskSystemParallelThreadPoolSleeping::run(IRunnable* r, int n) {
    runnable_ = r;
    total_tasks_ = n;
    next_task_.store(0);
    tasks_left_.store(n);
    cv_work_.notify_all();               // <-- (A) 未加锁直接通知

    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [&] { return tasks_left_.load() == 0; });
}

void workerLoop() {
    while (true) {
        int id = next_task_.fetch_add(1);
        if (id >= total_tasks_) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_work_.wait(lk);           // <-- (B) 裸 wait，无谓词检查！
            continue;
        }
        runnable_->runTask(id, total_tasks_);
        if (tasks_left_.fetch_sub(1) == 1) {
            cv_done_.notify_one();       // <-- (C) 未加锁通知主线程！
        }
    }
}
```

**深度诊断与完整修复**：

上述代码同时埋下了 **3 颗致命死锁炸弹**：

1. **炸弹 1（处 A + B：Worker 侧唤醒丢失）**：Worker 检查 `id >= total_tasks_` 后，在执行到 `(B)` 拿锁休眠之前的微秒级窗口里，主线程执行完 `next_task_.store(0)` 与 `(A) cv_work_.notify_all()`。通知落空后，所有 Worker 依次在 `(B)` 进入裸 `wait()` 永久睡眠！
2. **炸弹 2（处 C：Main 线程侧唤醒丢失）**：主线程在进入 `cv_done_.wait()` 之前检查谓词 `tasks_left_ == 0` 为假；恰在此时最后一个 Worker 执行 `tasks_left_.fetch_sub(1) == 1` 并未加锁调用 `cv_done_.notify_one()`；随后主线程才挂入 `cv_done_` 休眠队列——主线程永久卡死！
3. **炸弹 3（跨批次指针竞态）**：主线程覆写非原子 `runnable_` 与 `total_tasks_` 时没有互斥锁保护，正在醒来准备读 `total_tasks_` 的 Worker 会触发 C++ 未定义行为（Data Race）。

**彻底修复方案**：删除未受保护的原子快路径，将 `runnable_`、`total_tasks_`、`next_task_`、`tasks_left_` 的所有读写、谓词判断以及 `notify` 全部纳入同一把 `mtx_` 的严格保护下（参见第二节完整参考实现）。
{% enddetails %}

{% details 调试实战 2：Part B DAG 调度器在 `strict_diamond_deps_async` 偶发死锁与在重复依赖下必死锁 %}

**故障现象**：（1）在 `strict_diamond_deps_async` 压测中，偶尔出现 `sync()` 永不返回；（2）当自定义测试传入 `runAsyncWithDeps(taskB, 4, {launchA, launchA})` 时 100% 死锁。

**问题代码片段**：

```cpp
TaskID TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps(
    IRunnable* runnable, int num_total_tasks, const std::vector<TaskID>& deps) {
    TaskID id = next_id_++;
    auto* g = new TaskGroup{id, runnable, num_total_tasks, 0, num_total_tasks, 0, false};

    // 错误 1：先查已完成集合（锁外或分开加锁）
    std::vector<TaskID> pending;
    {
        std::lock_guard<std::mutex> lk(done_mtx_);
        for (TaskID d : deps) {
            if (!completed_set_.count(d)) pending.push_back(d); // 未去重！
        }
    }

    // <-- 致命竞态窗口：此刻 Worker 刚好完成了 pending 中的某个 d，
    //     把它加入 completed_set_ 并遍历了此时尚不包含 g->id 的 dependents[d]！

    // 错误 2：再获取图锁注册依赖
    {
        std::lock_guard<std::mutex> lk(graph_mtx_);
        g->remaining_deps = pending.size();
        for (TaskID d : pending) {
            dependents_[d].push_back(id);
        }
        if (g->remaining_deps == 0) ready_queue_.push_back(g);
    }
    return id;
}
```

**深度诊断与完整修复**：

1. **双锁分裂导致的 TOCTOU 竞态（Time-Of-Check to Time-Of-Use）**：主线程在释放 `done_mtx_` 后、获取 `graph_mtx_` 前，Worker 完成了前驱 `d`，检查 `dependents_[d]` 为空便直接结束；随后主线程把 `id` 塞进 `dependents_[d]` 并把 `g->remaining_deps` 设为 1——从此再也不会有任何线程去递减 `g->remaining_deps`，导致 `sync()` 永久死锁！
   - **修复**：`completed` 状态查询、更新与 `dependents_[d]` 注册、遍历**必须受同一把锁原子保护**！
2. **重复 `deps` 导致入度失配**：传入 `{A, A}` 时 `pending` 含两个 `A`，`g->remaining_deps = 2`；如果 `dependents_[A]` 去重只存一个 `id`，则 `A` 完工时仅减 1 次，`remaining_deps` 永远停在 1！即便 `dependents_[A]` 存了两个 `id`，更隐蔽的问题是如果在别的路径做了集合去重或状态标记就会崩坏。
   - **修复**：在单锁内对 `deps` 先去重（`std::unordered_set<TaskID>`），确保每条唯一的有向边 $(d \to \text{id})$ 仅令 `remaining_deps++` 一次、且仅向 `dependents_[d]` 追加一次。
{% enddetails %}

{% details 调试实战 3：测试末尾 `delete t;` 偶发崩溃（Segmentation Fault / `pthread_mutex_destroy` 报错） %}

**故障现象**：所有计算结果校验 `result.passed == true`，但在 `main.cpp` 第 1089 行执行 `delete t;` 销毁 `TaskSystem` 实例时偶发段错误或 `libc++abi: terminating` 崩溃。

**问题代码片段**：

```cpp
// Worker 线程结束任务时：
{
    std::unique_lock<std::mutex> lk(mtx_);
    --tasks_remaining_;
}
if (tasks_remaining_ == 0) {     // <-- Bug 1: 锁外读共享变量
    cv_done_.notify_one();       // <-- Bug 2: 锁外 notify 触发 Use-After-Free
}

// 析构函数中：
TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() {
    std::unique_lock<std::mutex> lk(mtx_);
    stop_ = true;
    cv_work_.notify_all();
    for (auto& t : workers_) {
        t.join();                // <-- Bug 3: 持锁调用 join() 必死锁！
    }
}
```

**深度诊断与完整修复**：

1. **Use-After-Free 析构竞态（Bug 1 & Bug 2）**：
   - 当最后一个 Worker 在临界区内执行完 `--tasks_remaining_` 并释放 `mtx_` 的那一瞬间，正在 `cv_done_.wait()` 中的主线程可能因虚假唤醒立即重获 `mtx_`，发现 `tasks_remaining_ == 0`，迅速从 `run()` 返回并执行 `delete t;`！
   - 析构函数销毁了成员变量 `cv_done_`；紧接着还在锁外的 Worker 执行 `cv_done_.notify_one()`，踩踏已被释放的内核条件变量结构体，立刻触发段错误！
   - **修复**：将 `if (--tasks_remaining_ == 0) cv_done_.notify_one();` 完整放回 `mtx_` 临界区内部。
2. **持锁 `join()` 死锁（Bug 3）**：
   - 析构函数持有 `mtx_` 调用 `t.join()`；被唤醒的 Worker 线程从 `cv_work_.wait(lk)` 返回前必须先重新获取 `mtx_`——析构线程等 Worker 退出，Worker 等析构线程放锁，100% 死锁！
   - **修复**：用独立花括号 `{ std::unique_lock<std::mutex> lk(mtx_); stop_ = true; cv_work_.notify_all(); }` 强制在 `for (auto& t : workers_) t.join();` 之前释放 `mtx_`。
{% enddetails %}
