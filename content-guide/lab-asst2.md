本精学导读基于 Stanford CS149 **Assignment 2: Building A Task Execution Library from the Ground Up** 官方实验文档、C++ 同步原语教程及全套测试框架源码，从第一性原理出发，系统拆解多核 CPU 任务运行时库的设计逻辑、线程同步协议、异步 DAG 拓扑调度器实现、硬件缓存一致性（MESI / 伪共享）调优策略与高频并发调试陷阱。

---

## 一、核心脉络与直觉建立

### 1.1 为什么现代并行软件不直接裸用 OS 线程？

在 [Asst 1 源码精解](../lab-asst1/) 中，你体验了手工划分线程与 ISPC 的 `launch[N]` 批量任务派发；但在真实的工程系统（如 Intel TBB、OpenMP Runtime、Apache Spark Executor、PyTorch Intra-op 线程池与 TensorFlow DAG Executor）中，应用算法几乎从不直接为每个细粒度工作单元调用 `std::thread` 或 `pthread_create`。核心矛盾在于**硬件并行度与算法并行粒度的失配**：

1. **创建与销毁延迟过高**：操作系统线程是重量级内核对象。当算法需要高频触发数千次轻量级批量计算（Bulk Task Launch）时，反复向内核申请和回收线程的开销会彻底吞噬并行计算收益。
2. **静态切分遭遇长尾拖累**：不同任务实例的计算量往往在运行期才能确定（如分形计算或非均匀数组迭代），静态划分极易造成部分核心早早空闲而慢核心拖垮整体延迟。
3. **跨阶段硬屏障浪费算力**：若连续计算阶段之间用同步屏障隔开，一旦某个阶段只包含少量任务（例如 16 核机器上仅 2 个或 9 个任务），其余核心只能干等；只有将依赖显式建模为**有向无环图**（DAG），运行时才能在满足数据依赖的前提下挖掘**跨批次并行度**（Inter-Launch Parallelism）。

Assignment 2 正是在操作系统内核与用户态并行算法之间，从零搭起这层**用户态任务执行运行时**（Task Execution Runtime）：

```text
  +----------------------------------------------------------------------+
  |  应用层算法：Mandelbrot / Ping-Pong / Fan-In / Reduction Tree / DAG  |
  +----------------------------------------------------------------------+
                 |  ITaskSystem::run() / runAsyncWithDeps() / sync()
                 v
  +----------------------------------------------------------------------+
  |  Assignment 2 运行时层（本实验核心）                                  |
  |   · Part A 同步批量派发：AlwaysSpawn -> Spin Pool -> Sleep Pool       |
  |   · Part B 异步任务图：  Waiting Table + Ready Queue + 零忙等 sync()  |
  +----------------------------------------------------------------------+
                 |  std::thread / std::mutex / std::condition_variable / std::atomic
                 v
  +----------------------------------------------------------------------+
  |  OS 内核调度器 (CFS / futex) + 多核硬件 (AWS c7g.4xlarge: 16 核 ARM64) |
  +----------------------------------------------------------------------+
```

### 1.2 接口契约、实验路线与评分标准

在 `itasksys.h` 中，运行时库对外暴露两个抽象接口：`IRunnable`（描述单个可并行实例）与 `ITaskSystem`（运行时调度引擎）：

```cpp
typedef int TaskID;

class IRunnable {
  public:
    virtual ~IRunnable();
    // task_id ∈ [0, num_total_tasks - 1]
    virtual void runTask(int task_id, int num_total_tasks) = 0;
};

class ITaskSystem {
  public:
    ITaskSystem(int num_threads); // 允许使用的最大工作线程数上限
    virtual ~ITaskSystem();
    virtual const char* name() = 0;

    // Part A：同步批量派发，返回时所有 num_total_tasks 个实例必须全部完成
    virtual void run(IRunnable* runnable, int num_total_tasks) = 0;

    // Part B：异步批量派发，立即返回唯一 TaskID；仅在 deps 中所有批次完成后方可执行
    virtual TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                    const std::vector<TaskID>& deps) = 0;

    // Part B：阻塞调用线程，直至此前所有提交的批次全部执行完毕
    virtual void sync() = 0;
};
```

实验遵循**渐进演化**的工程方法论，确保每一步都有完整可验证的运行时，再逐级消除前一阶段的瓶颈：

| 阶段与类名 | 线程管理模型 | 空闲 CPU 占用 | 跨 Launch 并发 | 评分占比与性能容差 |
| :--- | :--- | :---: | :---: | :--- |
| `TaskSystemSerial`（已提供） | 单线程就地串行 | 0% | 不支持 | 基准对照 |
| Part A Step 1：`TaskSystemParallelSpawn` | 每次 `run()` 现建并 `join` | 0% | 不支持 | 10 分（正确性 5 + 性能 5，相对参考 $\le 1.2\times$） |
| Part A Step 2：`TaskSystemParallelThreadPoolSpinning` | 构造期建池，空闲忙等自旋 | 100% | 不支持 | 20 分（正确性 10 + 性能 10，相对参考 $\le 1.2\times$） |
| Part A Step 3：`TaskSystemParallelThreadPoolSleeping` | 构造期建池，条件变量休眠 | $\approx 0\%$ | 不支持 | 20 分（正确性 10 + 性能 10，相对参考 $\le 1.2\times$） |
| Part B：`TaskSystemParallelThreadPoolSleeping` | 休眠线程池 + DAG 拓扑调度器 | $\approx 0\%$ | **支持** | 40 分（正确性 30 + 性能 10，相对参考 $\le 1.5\times$） |
| Writeup 实验报告 | 架构阐述 + 负载分析 + 自写测试 | — | — | 10 分 |

<div class="callout" markdown="1">
<strong>环境与评测硬性约束（避免无谓失分）</strong>

1. **官方评测平台**：AWS `c7g.4xlarge`（16 个 ARMv8.4 物理执行上下文，使用 `runtasks_ref_linux_arm` 评测）。**ARM64 是弱内存序架构**，在 x86-64 上靠 TSO 强内存序“侥幸跑过”的无锁数据竞争，在 `c7g.4xlarge` 上极易复现错误或死锁，提交前务必在 ARM64 Linux 实例上验证。
2. **禁止修改 `Makefile`**：批改脚本会直接将你提交的 `part_a/tasksys.{h,cpp}` 与 `part_b/tasksys.{h,cpp}` 放入干净的初始代码树编译，不要依赖额外的头文件或自定义构建标志。
3. **测试计分机制**：`run_test_harness.py` 对每个测试运行 5 轮，取**最小耗时**计算比值 $\text{PERF} = T_{\text{student}} / T_{\text{ref}}$。Part A 要求 $\text{PERF} < 1.2$，Part B（`-a` 模式）要求 $\text{PERF} < 1.5$，且**仅当所有正确性检查（含官方隐藏测试）通过时才授予性能分**。
</div>

---

## 二、量化成本模型与官方工作负载画像

要彻底回答 Writeup 问题 2（为什么有时串行版或现建线程版反而与高级线程池打平甚至胜出），必须建立定量时间模型，而非凭感觉猜测。

### 2.1 线程创建开销 vs 持久化线程池数学模型

在 Linux（含 AWS Graviton ARM64）中，构造一个 `std::thread` 底层触发 `pthread_create()` / `clone()` 系统调用，需经历四重开销：内核态 `task_struct` 与内核栈分配、用户栈 `mmap()` 与按需缺页中断、跨核 IPI 唤醒、以及 `join()` 时的资源回收与 `futex` 同步。创建并回收 $P = 16$ 个线程的单次固定开销 $T_{\text{spawn}}(P) = T_{\text{create}}(P) + T_{\text{join}}(P)$ 约为 **$150\text{–}500\ \mu\text{s}$**。

设基准测试包含 $B$ 次 Bulk Task Launch，单次 Launch 总计算量为 $W$，线程池派发与同步开销为 $T_{\text{sync}}(P)$（休眠线程池通常为 $15\text{–}40\ \mu\text{s}$，自旋线程池为数微秒），则三种架构的理想耗时对比为：

$$
T_{\text{Serial}}(B) = B \cdot W
$$

$$
T_{\text{AlwaysSpawn}}(B, P) \approx B \cdot \left( T_{\text{spawn}}(P) + \frac{W}{P} \right)
$$

$$
T_{\text{ThreadPool}}(B, P) \approx T_{\text{create}}(P) + B \cdot \left( T_{\text{sync}}(P) + \frac{W}{P} \right)
$$

由此立刻导出三个关键相变边界（Phase Transitions）：

1. **串行反超边界**：当单次总计算量满足 $W < T_{\text{sync}}(P) + W/P$，即 $W < \frac{P}{P-1} T_{\text{sync}}(P)$ 时，多线程唤醒、锁争用与跨核缓存行迁移的开销直接超过计算本身，**串行版本成为理论最优解**。
2. **AlwaysSpawn 追平边界**：当 $B = 1$ 且 $W/P \gg T_{\text{spawn}}(P)$ 时，单次线程创建开销在总耗时中的占比趋近于零，**AlwaysSpawn 与线程池性能几乎完全一致**。
3. **AlwaysSpawn 崩溃边界**：当 $B$ 很大（数千次）且单次计算量 $W/P$ 仅数十微秒时，$B \cdot T_{\text{spawn}}(P)$ 被线性放大成百上千倍，而线程池将 $T_{\text{create}}(P)$ 从乘以 $B$ 摊薄为常数 $1\times$，形成数量级领先。

### 2.2 官方 11 项性能测试与 DAG 压力测试精确画像

下表直接提取自 `tests/tests.h` 的真实参数，揭示每项测试专门用来“拷打”哪种运行时缺陷（可结合 [L05 负载均衡与动态调度](../lec05-perfopt1/) 对照阅读）：

| 测试名称 | 核心参数（来自 `tests/tests.h`） | 依赖拓扑（Async 模式） | 重点考察的运行时机制与性能结论 |
| :--- | :--- | :--- | :--- |
| `super_super_light` | $B=400$，$N=64$，$2^{15}$ 个 `int`（128 KB），`base_iters=0` 仅拷贝 | 400 步串行链（Ping-Pong） | 单次总计算极轻（常驻 L2 Cache），**Serial 通常最快**；考验线程池极低同步开销 |
| `super_light` | $B=400$，$N=64$，$2^{15}$ 个 `int`，`base_iters=32` | 400 步串行链 | 计算量跨过并行盈亏点，考验线程池能否压低锁争用并显著跑赢 Serial |
| `ping_pong_equal` | $B=400$，$N=64$，$2^{19}$ 个 `int`（2 MB），均匀迭代 | 400 步串行链 | 数据量突破单核 L2，测试常规数据并行吞吐 |
| `ping_pong_unequal` | 同上，但元素 $i$ 迭代次数随 $(N-i)/N$ 线性递减 | 400 步串行链 | 典型负载不均负载：**静态块划分会产生严重长尾**，必须使用动态任务领取 |
| `recursive_fibonacci` | $B=30$，$N=256$，每任务算 $\text{Fib}(25) = 121393$ | 30 批完全无依赖 | 纯计算密集型，批内任务多；警惕把 256 个子任务逐一 `new` 入队的内存分配开销 |
| `math_operations_in_tight_for_loop` | $B=2000$，$N=16$，每批 512 浮点超越函数运算 | 2000 步串行链（$i$ 依赖 $i-1$） | **AlwaysSpawn 灾难场**（需建 32,000 次线程）；Part B 考验单依赖快路径开销 |
| `math_operations_in_tight_for_loop_fewer_tasks` | $B=2000$，**$N=9$**，每批 512 浮点运算 | **2000 批完全无依赖！** | Part A 下每批仅用 $9/16$ 核（43.75% 算力空转）；Part B 异步版跨批并发吃满 16 核！ |
| `math_operations_in_tight_for_loop_fan_in` | 256 批（每批 $N=64$）+ 1 批 Reduce（$N=1$） | 256 路扇入到单 Reduce 节点 | 考验大入度依赖追踪与跨批次重叠执行 |
| `math_operations_in_tight_for_loop_reduction_tree` | 32 批（每批 $N=64$）+ 31 批二叉树 Reduce（每批 $N=1$） | 5 层满二叉树汇聚（16+8+4+2+1） | 考验树状依赖中任意一对子树完工即刻触发父节点执行的流水化能力 |
| `spin_between_run_calls` | 批 1：$N=1$ 轻任务；批 2：$N=2$ 个 $\text{Fib}(40)$；批 3：$N=1$ | 批 3 依赖批 1 和批 2 | **Spinning 线程池照妖镜**：批 2 仅需 2 核，其余 14 核若忙等会抢占 CPU/功耗并拖慢计算 |
| `mandelbrot_chunked` | **$B=1$**，$N=128$，$1600\times 1200$ 连续行块 | 1 批无依赖 | $B=1$ 且计算极重，**AlwaysSpawn 与线程池性能持平**；因行块计算量不均必须动态领取 |
| `strict_graph_deps_{small,med,large}_async` | 分别含 4 / 100 / **1000 节点**、至多 2 / 1000 / **20,000 条边** | 随机 DAG（每节点 1–15 任务） | 严格校验所有前驱标志位；考验 DAG 调度器是否为 $O(|V| + |E|)$ 复杂度 |

---

## 三、C++ 同步原语第一性原理与 `tutorial.cpp` 深度剖析

实验附带的 `tutorial/README.md` 与 `tutorial/tutorial.cpp` 演示了 `std::thread`、`std::mutex`、`std::condition_variable` 与 `std::atomic` 的基础用法。在直接写线程池之前，有必要从底层原理吃透其中隐藏的工程细节。

### 3.1 `std::mutex`、RAII 与 `std::atomic` 的分工边界

1. **RAII 锁管理**：尽量不要手写裸 `mtx.lock()` / `mtx.unlock()`（异常或提前 `return` 极易漏解锁）。普通临界区使用 `std::lock_guard<std::mutex>`，需要配合条件变量或中途手动解锁时使用 `std::unique_lock<std::mutex>`。
2. **原子变量不是免费的**：`std::atomic<int>` 保证单个变量的读-改-写（RMW，如 `fetch_add`）原子性，但其硬件代价取决于内存序与缓存行归属（详见 [L14 缓存一致性](../lec14-coherence/) 与 [L15 内存一致性模型](../lec15-consistency/)）：
   - 仅计数且不发布其他非原子数据时，用 `std::memory_order_relaxed` 避免多余的内存栅栏指令（在 ARM64 上可省去昂贵的 `dmb ish` / `ldar` / `stlr` 同步开销）；
   - 当一个线程写入非原子数据（如任务结果数组），再通过原子标志通知另一线程读取时，必须构成 **Release-Acquire 同步对**（写者 `memory_order_release`，读者 `memory_order_acquire`），否则 ARM64 的乱序执行与 Store Buffer 可能导致读者看到未写完的脏数据。

### 3.2 解剖 `tutorial/tutorial.cpp`：为何教学写法不能直接照搬进线程池？

仔细阅读 `tutorial/tutorial.cpp` 第 83–111 行的条件变量示例，你会发现一个极富启发性的细节：

```cpp
// tutorial/tutorial.cpp 中的教学代码（简化节选）
void signal_fn(ThreadState* s) {
    s->mutex_->lock();
    while (s->counter_ < s->num_waiting_threads_) {
        s->mutex_->unlock();
        s->condition_variable_->notify_all(); // 反复解锁并自旋广播！
        s->mutex_->lock();
    }
    s->mutex_->unlock();
}

void wait_fn(ThreadState* s) {
    std::unique_lock<std::mutex> lk(*s->mutex_);
    s->condition_variable_->wait(lk);         // 裸 wait，没有任何谓词检查！
    s->counter_++;
}
```

为什么 `signal_fn` 被迫写成一个不断 `unlock -> notify_all -> lock` 的**自旋广播循环**？答案正是因为 `wait_fn` 调用了不带谓词的裸 `wait(lk)`：如果 `signal_fn` 只发一次 `notify_all()`，而此时 `wait_fn` 线程还没执行到 `wait(lk)`，信号就会丢失，`wait_fn` 随后睡死。教学代码通过让发信线程不断重试 `notify_all()` 掩盖了这一竞态，但这在高性能线程池中是绝对不可接受的——**通知线程绝不能忙等重试，工作线程也绝不能裸等**。

生产级条件变量同步必须严格遵守**四大并发铁律**：

#### 铁律 1：修改共享谓词必须在持有同一把互斥锁期间完成（根治 Lost Wakeup）

若主线程试图“省锁”，在未持 `mtx_` 时把 `tasks_ready` 设为 `true` 并调用 `notify_all()`，就会暴露出经典的**唤醒丢失交错窗口**：

| 时间步 | Worker 线程（准备休眠） | Main 线程（提交新批次） | 共享状态与后果 |
| :---: | :--- | :--- | :--- |
| $t_1$ | 获取 `mtx_` | — | Worker 独占锁 |
| $t_2$ | 检查谓词：`tasks_ready == false` | — | Worker 判定无任务，准备休眠 |
| $t_3$ | — | **未持锁**：置 `tasks_ready = true` | 谓词已变为真 |
| $t_4$ | — | **未持锁**：调用 `cv.notify_all()` | 内核等待队列为空，**信号永久丢失** |
| $t_5$ | 调用 `cv.wait(lk)`：原子释放 `mtx_` 并入睡 | 进入 `cv_done.wait()` 等待 Worker 完工 | **永久双向死锁（CPU 0%）** |

**第一性原理证明**：`cv.wait(lk)` 在内核层面唯一保证的原子操作，是**释放 `mtx_` 与将当前线程挂入等待队列两步不可分割**。只要 Main 线程修改谓词时也必须持有 `mtx_`，就从数学上消除了 $t_2 \to t_5$ 的并发穿插：
- 若 Main 先拿到 `mtx_`，改完谓词解锁后 Worker 才进入 $t_1$，Worker 在 $t_2$ 必然看到谓词为真、根本不入睡；
- 若 Worker 先拿到 `mtx_`，Main 被阻塞直到 $t_5$ 的 `cv.wait(lk)` 原子解锁并把 Worker 放进等待队列，此时 Main 随后的 `notify_all()` 必然精准命中！

#### 铁律 2：永远使用带谓词的重载 `cv.wait(lk, pred)`（抵御 Spurious Wakeup）

POSIX 明确允许 `pthread_cond_wait` 在没有收到任何通知的情况下发生**虚假唤醒**（Spurious Wakeup，源于信号中断或底层 `futex` 竞争）；此外，在多线程场景下，即便你被合法唤醒，最后一个任务也可能已被另一个先拿到锁的 Worker 抢走。带谓词的重载本质上展开为 `while (!pred()) wait(lk);`，确保退出 `wait` 时业务不变量必然成立。

#### 铁律 3：在持锁期间调用 `notify_one()` / `notify_all()`（防止析构竞态 Use-After-Free）

初学者常把 `cv_done_.notify_one()` 写在解锁之后，这会在多线程生命周期结束时触发隐蔽的 **Use-After-Free 崩溃**：

```cpp
// 危险写法：析构竞态（Use-After-Free）！
{
    std::unique_lock<std::mutex> lk(mtx_);
    --tasks_remaining_;
} // <-- 解锁瞬间，若主线程因虚假唤醒看到 tasks_remaining_ == 0，
  //     主线程立刻从 run() 返回并执行 delete task_system，销毁 cv_done_！
cv_done_.notify_one(); // <-- 访问已释放内存中的条件变量 -> Segfault / UB！
```

只要在**持有 `mtx_` 期间调用 `notify`**，主线程即便被立刻唤醒，也必须等 Worker 执行完 `notify` 并解锁后才能重新拿锁离开 `wait()`，从而严格保证条件变量对象在通知完成前不会被析构。同时，现代 Linux glibc NPTL 的 **Wait Morphing** 优化会在持锁 `notify` 时直接将等待线程从 CV 队列无痛迁移到 Mutex 队列，不会产生多余的唤醒再休眠抖动。

#### 铁律 4：严格执行四步安全停机协议（Destructor Shutdown Protocol）

关闭休眠线程池时，必须严格按以下顺序操作：
1. 获取互斥锁 `mtx_`；
2. 将终止标志 `stop_` 置为 `true`；
3. 在持锁状态下调用 `cv_work_.notify_all()` 唤醒全部沉睡线程；
4. **先释放互斥锁 `mtx_`**，再循环调用 `worker.join()`（若持锁 `join`，被唤醒的 Worker 卡死在 `wait()` 返回前的重新加锁步骤，与析构函数构成经典死锁）。

---

## 四、Part A 实战剖析：同步批量派发的三级演进

### 4.1 关键设计决策：任务分配与硬件并发预算

1. **动态原子领取优于静态划分**：在 `ping_pong_unequal` 与 `mandelbrot_chunked` 中，各 `task_id` 耗时相差悬殊。维护共享游标 `next_task`，让每个空闲线程通过原子递增或短临界区领取下一个未执行的 `task_id`，仅需数十纳秒同步成本即可自动消除长尾拖累。
2. **严守 `num_threads` 预算，杜绝超额订阅（Oversubscription）**：
   - 在 `TaskSystemParallelSpawn` 与 `TaskSystemParallelThreadPoolSpinning` 中，调用 `run()` 的**主线程本身占据一个活跃 OS 线程**。因此最多只能额外创建 `num_threads - 1` 个工作线程，让主线程作为 Worker 0 共同参与计算！如果在 16 核机器上另起 16 个工作线程再让主线程忙等，17 个活跃线程争夺 16 个物理核会立刻引发 CFS 调度器频繁抢占与缓存污染。
   - 在 `TaskSystemParallelThreadPoolSleeping`（含 Part B）中，主线程在 `run()` / `sync()` 内进入内核休眠不耗 CPU，且在 Part B 的 `runAsyncWithDeps()` 中需要立即返回主逻辑继续建图，因此线程池应创建足额 `num_threads` 个工作线程。

### 4.2 Step 1 & Step 2 核心代码路径剖析

**Step 1：`TaskSystemParallelSpawn`** —— 仅按需派生 `std::min(num_threads_, num_total_tasks) - 1` 个线程，主线程同步参与原子动态领取；当任务数或线程数 $\le 1$ 时零线程开销直跑。

**Step 2：`TaskSystemParallelThreadPoolSpinning`** —— 初学者写自旋线程池最容易踩中两个深坑：
- **坑 1（跨批次指针数据竞争）**：工作线程无锁读非原子的 `cur_runnable_` 与 `cur_total_tasks_`，在连续两次高频 `run()` 之间，上一批刚醒来的慢线程可能读到主线程正在覆写的半成品状态。
- **坑 2（空闲自旋写失效风暴）**：工作线程在空闲循环里反复加锁 `mtx_.lock()` 或执行 `atomic.fetch_add()`，在 MESI 协议下不断广播 `BusRdX` 独占请求，彻底打爆片上互连总线。

最优解是**双层守卫架构（只读原子自旋 + 短临界区认领）**：空闲时只执行 `remaining_to_claim_.load(std::memory_order_acquire)`，多核共享读使缓存行稳定停留在 **MESI Shared（S）** 状态，零总线流量；仅当确认有未领任务时才拿短锁读取批次指针并递增 `next_task_`。

<details class="problem-details">
<summary>完整参考实现：Part A Step 1（AlwaysSpawn）与 Step 2（Spinning Thread Pool）</summary>
<div class="details-body" markdown="1">

#### 1. `TaskSystemParallelSpawn`（主线程协同 + 原子动态领取）

```cpp
// part_a/tasksys.h 中为 TaskSystemParallelSpawn 添加私有成员：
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

    // 主线程作为最后一个执行上下文参与动态领取，避免超额订阅
    worker_fn();

    for (auto& t : workers) {
        t.join();
    }
}
```

#### 2. `TaskSystemParallelThreadPoolSpinning`（零空闲总线风暴 + 无跨批次竞态）

```cpp
// part_a/tasksys.h 中为 TaskSystemParallelThreadPoolSpinning 添加私有成员：
// int num_threads_;
// std::vector<std::thread> workers_;
// std::mutex mtx_;
// IRunnable* cur_runnable_ = nullptr;
// int cur_total_tasks_ = 0;
// int next_task_ = 0;
// alignas(64) std::atomic<int> remaining_to_claim_{0};
// alignas(64) std::atomic<int> tasks_done_{0};
// alignas(64) std::atomic<bool> stop_{false};

TaskSystemParallelThreadPoolSpinning::TaskSystemParallelThreadPoolSpinning(int num_threads)
    : ITaskSystem(num_threads), num_threads_(num_threads) {
    int num_workers = std::max(0, num_threads_ - 1);
    workers_.reserve(num_workers);
    for (int i = 0; i < num_workers; ++i) {
        workers_.emplace_back([this]() {
            while (true) {
                // 纯读轮询：缓存行保持 MESI Shared，零写失效流量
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

    // 主线程同样参与任务认领与执行，直至全部完成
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

</div>
</details>

### 4.3 Step 3：`TaskSystemParallelThreadPoolSleeping` 状态机与完整实现

在 `spin_between_run_calls` 中，第 2 批仅有 2 个重型 $\text{Fib}(40)$ 任务；休眠线程池通过双条件变量（`cv_work_` 调度工作线程、`cv_done_` 阻塞主线程）让闲置线程彻底让出 CPU 核心。其完整状态流转如下：

```text
  ======================= Main Thread (run / dtor) =======================

   [IDLE]
     |  run(runnable, N):
     |    lock(mtx_)
     |    cur_runnable_ = runnable; cur_total_tasks_ = N;
     |    next_task_ = 0; tasks_remaining_ = N;
     |    (N == 1 ? cv_work_.notify_one() : cv_work_.notify_all())
     v
   [WAITING_DONE] --- cv_done_.wait(lk, tasks_remaining_ == 0)
     |                     ^
     | (最后完成者唤醒)     |  last worker: under mtx_
     v                     |    if (--tasks_remaining_ == 0)
   [RETURN]                |        cv_done_.notify_one()
                           |
  ======================= Worker Threads (x num_threads) =================

   [SLEEPING] <--- cv_work_.wait(lk, stop_ || next_task_ < cur_total_tasks_)
     |    ^
     |    +--------------------------------+ (完成后回到下一轮领取)
     v                                     |
   (stop_ && 无剩余任务) -> [EXIT]          |
     | (else: under mtx_)                  |
     v                                     |
   [CLAIMING]   task_id = next_task_++     |
                拷贝 (runnable, total)     |
                unlock(mtx_)               |
     |                                     |
     v                                     |
   [EXECUTING]  runnable->runTask(id, N)  <-- 绝不持锁执行！
     |                                     |
     v                                     |
   [COMPLETING] lock(mtx_)                 |
                if (--tasks_remaining_ == 0) cv_done_.notify_one()
                unlock(mtx_) --------------+
```

<details class="problem-details">
<summary>完整参考实现与不变量证明：Part A Step 3（Sleeping Thread Pool）</summary>
<div class="details-body" markdown="1">

```cpp
// part_a/tasksys.h 中为 TaskSystemParallelThreadPoolSleeping 添加私有成员：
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

                // 必须在锁外执行实际任务！
                runnable->runTask(task_id, total_tasks);

                {
                    std::unique_lock<std::mutex> lk(mtx_);
                    if (--tasks_remaining_ == 0) {
                        // 持锁通知主线程，彻底杜绝 Use-After-Free 析构竞态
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

    // 同一把锁从参数发布无缝衔接至 cv_done_.wait，数学上杜绝唤醒丢失
    cv_done_.wait(lk, [this]() {
        return tasks_remaining_ == 0;
    });
}
```

**核心正确性不变量证明**：
1. **跨批次零污染**：`run()` 仅在 `tasks_remaining_ == 0` 成立后返回，此时上一批必然满足 `next_task_ == cur_total_tasks_` 且所有工作线程已结束对上一批 `runnable` 的访问，绝不可能出现新旧批次状态混叠。
2. **双向零唤醒丢失**：`run()` 在单次持锁区间内完成状态写入、`cv_work_` 通知与进入 `cv_done_.wait()`；Worker 在持锁区间内递减 `tasks_remaining_` 并触发 `cv_done_.notify_one()`，两个方向均不存在未受锁保护的竞态窗口。

</div>
</details>

---

## 五、Part B 实战剖析：异步 DAG 任务图运行时引擎

在 Part A 中，每一次 `run()` 都是一道硬屏障：例如在 `math_operations_in_tight_for_loop_fewer_tasks` 中，每批仅有 9 个任务，16 核机器上每批都有 7 个核心被迫闲置；而在官方的菱形任务图（`launchA` $\to$ `launchB`(2) & `launchC`(6) $\to$ `launchD`(32)）中，同步模式无法并行执行 `launchB` 与 `launchC`。

Part B 通过 `runAsyncWithDeps()` 与 `sync()` 将控制流与数据流解耦，让调用线程瞬间将整张计算图异步提交给运行时，由线程池按照拓扑依赖动态调度所有就绪节点。

### 5.1 架构选型：$O(|V| + |E|)$ 在线并发 Kahn 拓扑排序

初学者常犯的性能错误是：把所有未就绪批次丢进一个 `waiting_list`，每当任意批次完工就全量扫描 `waiting_list` 检查依赖是否全部完成。面对 `strict_graph_deps_large_async`（1000 节点、20,000 条边）或 `fan_in`（256 路汇聚），这种 $O(|V|^2)$ 扫描会长时间霸占全局互斥锁，导致其余 15 个工作线程陷入锁饥饿。

工业级 DAG 运行时采用**在线并发 Kahn 拓扑排序**，整张图每条边精确访问一次，总图维护复杂度严格收敛至 $O(|V| + |E|)$。其核心由四大轻量级结构组成：

1. **批次级节点描述符 `TaskGroup`**（禁止展开子任务）：一个 Bulk Launch（哪怕有 256 个子任务）只对应**一个** `TaskGroup` 结构体，记录 `next_task_id` 与 `tasks_remaining`。单次提交的队列操作与内存开销从 $O(N)$ 降至 $O(1)$。
2. **指针稳定的全局节点表 `std::vector<std::unique_ptr<TaskGroup>> groups_`**:
   - 利用官方保证单调递增（不会溢出 $2^{31}$）的 `TaskID = 0, 1, 2, ...`，以数组下标 $O(1)$ 直寻任意前置依赖，彻底消除 `std::unordered_map` 哈希开销；
   - **致命陷阱防范**：必须存储 `std::unique_ptr<TaskGroup>` 而非值类型 `std::vector<TaskGroup>`！因为 `std::vector<TaskGroup>` 扩容时会搬迁旧元素内存地址，瞬间让 `ready_queue_` 和正在执行任务的 Worker 手中的 `TaskGroup*` 变成悬空指针（Dangling Pointer）导致段错误！
3. **逆向邻接表 `dependents` + 剩余入度 `remaining_deps`**:
   - 若新批次 $Y$ 依赖尚未完成的批次 $X$，则 `Y->remaining_deps++` 且 `X->dependents.push_back(Y->id)`；
   - 当 $X$ 的最后一个任务完成（`--X->tasks_remaining == 0`）时，仅遍历 `X->dependents`，将每个下游的 `remaining_deps` 减 1；一旦归零立即推入 `ready_queue_` 并唤醒工作线程。
4. **就绪队列 `std::deque<TaskGroup*> ready_queue_` + 全局 `unfinished_groups_` 计数器**：
   - Worker 仅在 `g->next_task_id == g->num_total_tasks` 时才把 `g` 弹出 `ready_queue_`；
   - `sync()` 在 `cv_sync_` 上休眠等待 `unfinished_groups_ == 0`，实现真正零忙等同步。

```text
  Caller Thread
    |
    |-- runAsyncWithDeps(runnable, N, deps)
    |       |  (under mtx_)
    |       v
    |   创建 TaskGroup g (id = groups_.size())
    |       |-- 遍历去重后的 deps：若 !groups_[d]->completed
    |       |       g->remaining_deps++
    |       |       groups_[d]->dependents.push_back(g->id)
    |       |
    |       |-- g->remaining_deps > 0  ==> 留在 Waiting 状态 (groups_[id])
    |       +-- g->remaining_deps == 0 ==> 若 N==0 直接标记完成，否则入 ready_queue_ 并唤醒 Worker
    |       |
    |       v  (立即返回 id，绝不阻塞主线程！)
    |
    |-- sync()
            |  (under mtx_)
            v
        cv_sync_.wait(lk, unfinished_groups_ == 0)   <-- 零忙等内核休眠
                                  ^
                                  |  (unfinished_groups_ 归零时触发)
  ========================= Worker Thread Pool (x P) =========================
                                  |
      +---------------------------+----------------------------+
      v                                                        |
  [ready_queue_ (FIFO)]                                        |
   取 front() -> g，领 task_id = g->next_task_id++             |
   若已领完 -> pop_front()                                      |
      |                                                        |
      v (unlock mtx_)                                          |
  g->runnable->runTask(task_id, N)                             |
      |                                                        |
      v (lock mtx_)                                            |
  if (--g->tasks_remaining == 0):                              |
      g->completed = true;  unfinished_groups_--               |
      若 unfinished_groups_ == 0 -> cv_sync_.notify_all() -----+
      遍历 child in g->dependents:
          if (--child->remaining_deps == 0):
              (若 child->num_total_tasks == 0 则级联完成，否则入 ready_queue_ 并唤醒)
```

### 5.2 五大必过边界条件与契约（隐藏测试用例高发区）

官方文档明确提示评分脚本会运行未公开的正确性测试集，以下 5 类边界条件与接口契约务必全部闭环：

1. **已完成依赖（Already-Completed Dependency）**：调用 `runAsyncWithDeps()` 时，`deps` 中的某个前驱可能早在后台执行完毕。必须在**同一把 `mtx_` 锁保护下**检查 `groups_[dep_id]->completed`，已完成则跳过，绝不可计入 `remaining_deps`（否则该节点永无前驱来减入度，必然死锁）。
2. **重复依赖 ID（Duplicate Dep IDs）**：若调用者传入 `deps = {A, A}`，不做去重会导致 `remaining_deps` 加 2；若只向 `A->dependents` 添加一次或逻辑不对称就会永久卡死。针对 `deps.size() == 1` 走零分配快路径，`deps.size() > 1` 时去重后再挂边。
3. **零任务空批次（`num_total_tasks == 0`）**：若提交了 `num_total_tasks == 0` 的空批次 `B`，且下游 `C` 依赖 `B`，则 `B` 不能进入 `ready_queue_`（没有合法 `task_id` 可执行），而必须在 `B` 自身依赖清零瞬间立刻级联触发完成事件去解锁 `C`。使用**迭代式队列**实现 `completeGroupLocked()` 还能防止极长空节点链引发递归栈溢出。
4. **`sync()` 之后继续引用旧 `TaskID`**：应用完全可能先 `sync()` 一次，再把 `sync()` 之前的 `TaskID` 传给后续 `runAsyncWithDeps()` 作为依赖。因此**切勿在 `sync()` 中 `clear()` 清空 `groups_`**，保留轻量完成记录即可 $O(1)$ 安全查询。
5. **`run()` 复用契约**：官方规范保证单个程序不会混用 `run()` 与未 `sync()` 的 `runAsyncWithDeps()`，且不会从外部多线程并发调用 `ITaskSystem`。因此 Part B 中 `run()` 可简洁地实现为 `runAsyncWithDeps(runnable, num_total_tasks, {}); sync();`（当然，若为了追求极轻同步负载的极限延迟，也可单独保留直通快路径）。

<details class="problem-details">
<summary>完整参考实现：Part B <code>TaskSystemParallelThreadPoolSleeping</code>（完整异步 DAG 调度器）</summary>
<div class="details-body" markdown="1">

```cpp
// part_b/tasksys.h 中添加以下声明与成员：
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
//     void completeGroupLocked(TaskGroup* root);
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
    sync(); // 防御性收尾：确保所有已提交异步任务在停机前全部完成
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

        // 无锁并发执行
        runnable->runTask(task_id, total_tasks);

        {
            std::unique_lock<std::mutex> lk(mtx_);
            if (--group->tasks_remaining == 0) {
                completeGroupLocked(group);
            }
        }
    }
}

// 前置条件：调用者已持有 mtx_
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
                    // 零任务节点依赖清零后瞬间完成，迭代级联解锁下游
                    newly_completed.push_back(child);
                } else {
                    ready_queue_.push_back(child);
                    newly_ready_tasks += child->num_total_tasks;
                }
            }
        }
        // 节点已终结，及时回收其邻接表堆内存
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

    // 快路径优化：0 或 1 个依赖时零容器堆分配，覆盖绝大多数链式测试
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
    runAsyncWithDeps(runnable, num_total_tasks, {});
    sync();
}
```

</div>
</details>

---

## 六、微架构性能深潜：锁争用、伪共享（MESI）与冲刺 $\text{PERF} < 1.0$

通过全部正确性测试只是第一步；在 16 核 AWS `c7g.4xlarge` 上把所有测试压到 $\text{PERF} < 1.0$，还必须直面硬件微架构层面的两大性能瓶颈（关联阅读：[L06 局部性与伪共享](../lec06-perfopt2/)、[L14 缓存一致性协议](../lec14-coherence/)）：

### 6.1 锁争用、惊群效应与伪共享（False Sharing）

1. **锁争用与惊群效应（Thundering Herd）**：在 `super_super_light` 中，单次 `runTask()` 仅拷贝 512 个 `int`（2 KB，L1 Cache 内耗时不足 300 ns）。如果每次仅有 1–2 个任务就绪却无脑调用 `notify_all()`，16 个核心同时被内核唤醒去争抢同一把 `std::mutex`，跨核缓存行迁移与 `futex` 仲裁耗时高达数微秒，同步开销瞬间反超计算本身 10 倍以上。
2. **伪共享（False Sharing）与 MESI 乒乓风暴**：x86-64 与 ARM Graviton3 均以 **64 字节 Cache Line** 为最小一致性粒度。如果在 `TaskSystem` 类中把 `std::atomic<int> remaining_to_claim_` 与 `std::atomic<int> tasks_done_`（或按线程索引的 `int worker_done[16]`）紧挨着排布在同一缓存行中，Core 0 递减 `remaining_to_claim_` 必须通过总线广播 `BusRdX` 独占该 64B 缓存行，强行令 Core 1 正在更新 `tasks_done_` 的私有缓存副本失效（MESI 状态从 `M` 强制退化为 `I`），造成数百周期的缓存行乒乓（Cache Line Ping-Pong）。
3. **对齐隔离修复**：对跨核高频独立写入的原子变量施加 `alignas(64)`（或 C++17 的 `std::hardware_destructive_interference_size`），强制隔离到不同缓存行。

### 6.2 交互实验：MESI 缓存一致性与伪共享模拟器

操作下方模拟器，亲自验证以下两组场景，直观感受缓存一致性流量如何主导轻量级线程池的扩展性：

- **实验 A（模拟伪共享 / 写自旋）**：让 Core 0 与 Core 1 交替对同一地址执行 `Write`（对应未加 `alignas(64)` 的相邻原子计数器，或在自旋循环中误用 `fetch_add`），观察总线上高频触发的 `BusRdX` 与 `Modified -> Invalid` 失效乒乓。
- **实验 B（模拟 `Spinning` 线程池只读轮询）**：让多个核心连续对同一地址执行 `Read`（对应 `remaining_to_claim_.load(acquire)`），观察所有核心稳定停留在 **Shared（S）** 状态，总线失效流量归零！

<div data-widget="cs149-mesi-sim"></div>

### 6.3 冲刺 $\text{PERF} < 1.0$ 的系统级微优化与调试工具箱

| 维度 | 常见低效写法 | 高性能工程写法 | 受益最显著的基准测试 |
| :--- | :--- | :--- | :--- |
| **入队粒度** | 把 `num_total_tasks` 个子任务逐个 `push` 进队列 | 每批仅存 1 个 `TaskGroup*`，按 `next_task_id++` 领取 | `recursive_fibonacci`、`fan_in` |
| **精准唤醒** | 任何时候一律 `notify_all()` | 仅 1 个新任务就绪时调用 `notify_one()`，抑制惊群 | `spin_between_run_calls`、`strict_diamond_deps_async` |
| **依赖建图快路径** | 每次 `runAsyncWithDeps` 无条件构造 `unordered_set` | `deps.size() <= 1` 零堆分配快路径；永不持锁调用 `runTask()` | `math_operations_in_tight_for_loop_async`（2000 批链式依赖） |
| **节点寻址** | `std::unordered_map<TaskID, TaskGroup>` 哈希查找 | `std::vector<std::unique_ptr<TaskGroup>>` 下标 $O(1)$ 直寻 | `strict_graph_deps_large_async` |
| **缓存行隔离** | 热点原子变量与互斥锁紧密相邻 | 对高频跨核写原子计数器使用 `alignas(64)` 隔离 | `super_light`、`ping_pong_equal` |

**高效调试与自定义测试指南（对应 Writeup 问题 3）**：
- **极简复现**：先跑 `./runtasks -n 4 simple_test_sync` 与 `simple_test_async`（仅 2 批 × 3 任务），适合单步断点与日志追踪。
- **数据竞争扫描**：临时在编译命令中加入 `-fsanitize=thread -g`（ThreadSanitizer，注意提交前还原 `Makefile`），能在几秒内精准捕获跨批次非原子读写与锁序隐患。
- **高含金量自定义测试设计**（写入 `tests/tests.h` 的 `yourTest()` 并在 `tests/main.cpp` 注册）：不要只写简单的数组加法，可以专门构造**压力边界组合测试**——例如“1000 轮连续 `sync()` + 重复 `deps = {id, id}` + 零任务空节点串接菱形图 + 已完成历史 `TaskID` 二次依赖”，这类测试往往能直接抓出常规测试测不出来的深层 Bug，并成为 Writeup 问题 3 的绝佳素材。

---

## 七、工程自测与并发调试实战题

以下四道题目均提炼自 CS149 历年真实高频 Bug 与核心架构权衡。建议先独立推演具体的线程交错时序（Interleaving）或数学定量结论，再展开解答核对。

### 自测题 1：Part A 休眠线程池在 `super_super_light` 上约 1% 概率永久挂死

某同学为了“减少加锁次数”，写出了如下 Part A `TaskSystemParallelThreadPoolSleeping` 代码。它在 `mandelbrot_chunked` 上 100% 通过，但在 400 轮高频循环的 `super_super_light` 上偶发卡死，此时 `top` 显示 CPU 占用率为 0%。请精准找出其中的 **3 处并发缺陷** 并给出修复原则。

```cpp
// 成员：std::atomic<int> next_task_{0}; std::atomic<int> tasks_left_{0};
//       int total_tasks_ = 0; IRunnable* runnable_ = nullptr;

void TaskSystemParallelThreadPoolSleeping::run(IRunnable* r, int n) {
    runnable_ = r;
    total_tasks_ = n;
    next_task_.store(0);
    tasks_left_.store(n);
    cv_work_.notify_all();               // (A) 未持锁通知

    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [&] { return tasks_left_.load() == 0; });
}

void workerLoop() {
    while (true) {
        int id = next_task_.fetch_add(1);
        if (id >= total_tasks_) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_work_.wait(lk);           // (B) 裸 wait 无谓词
            continue;
        }
        runnable_->runTask(id, total_tasks_);
        if (tasks_left_.fetch_sub(1) == 1) {
            cv_done_.notify_one();       // (C) 未持锁通知
        }
    }
}
```

<details class="problem-details">
<summary>展开深度诊断与修复方案</summary>
<div class="details-body" markdown="1">

上述代码同时埋下了 **3 颗致命并发炸弹**：

1. **缺陷 1（处 A + B：Worker 侧唤醒丢失）**：Worker 执行 `id >= total_tasks_` 为真后，尚未拿到 `mtx_` 进入 `(B) cv_work_.wait(lk)`；恰在这个微秒级窗口里，Main 线程完成 `next_task_.store(0)` 并执行 `(A) cv_work_.notify_all()`。通知落空后，所有 Worker 依次在 `(B)` 进入无谓词裸 `wait`，永久沉睡！
2. **缺陷 2（处 C：Main 线程侧唤醒丢失）**：Main 线程在 `cv_done_.wait()` 中先检查谓词 `tasks_left_ == 0` 为假，尚未释放 `mtx_` 挂入等待队列；此时最后一个 Worker 执行 `tasks_left_.fetch_sub(1) == 1` 并在未持 `mtx_` 时调用 `(C) cv_done_.notify_one()`。信号丢弃后 Main 线程才入睡，永久卡死！
3. **缺陷 3（跨批次数据竞争）**：Main 线程在无锁状态下改写非原子的 `runnable_` 与 `total_tasks_`，若前一批刚被唤醒的 Worker 仍在读 `total_tasks_`，即构成 C++ 未定义行为（Data Race），在 ARM64 上更可能因指令重排看到旧指针配新任务数。

**修复原则**：废除无锁发布与裸 `wait`，让 `run()` 的状态发布、`cv_work_` 唤醒与 `cv_done_.wait()` 共享同一把 `mtx_`；Worker 领任务用带谓词的 `cv_work_.wait(lk, ...)`；递减 `tasks_remaining_` 与调用 `cv_done_.notify_one()` 必须在持锁状态下完成（即第四节 4.3 完整参考实现）。

</div>
</details>

---

### 自测题 2：Part B 在 `strict_graph_deps_large_async` 上随机段错误（Segfault）与偶发死锁

某同学在 Part B 中定义了：

```cpp
std::vector<TaskGroup> groups_;       // 注意：值类型 vector！
std::deque<TaskGroup*> ready_queue_;  // 存放 &groups_[id]
```

测试小图（`simple_test_async`、`strict_diamond_deps_async`）全部秒过，但在 1000 节点的 `strict_graph_deps_large_async` 上频繁触发 `Segmentation fault`；此外，当调用者传入 `deps = {id0, id0}` 时程序永久挂死。请剖析这两个问题的根因。

<details class="problem-details">
<summary>展开根因剖析与修复方案</summary>
<div class="details-body" markdown="1">

1. **段错误根因：`std::vector` 扩容引发悬空指针（Pointer Invalidation）**：
   - 小图节点数少，没有触发或极少触发并发扩容；在 1000 节点的 `strict_graph_deps_large_async` 中，主线程一边不断 `groups_.push_back(...)`，工作线程一边从 `ready_queue_` 取出旧元素的裸指针 `TaskGroup*` 并执行 `group->runnable->runTask(...)` 与 `--group->tasks_remaining`。
   - 一旦 `groups_` 触发倍增扩容（`realloc` + 移动构造 + 释放旧数组），`ready_queue_` 和所有正在运行的工作线程所持有的 `TaskGroup*` **瞬间全部指向已被 `free` 的悬空内存**，立刻引发段错误或静默内存损坏！
   - **修复**：改为 `std::vector<std::unique_ptr<TaskGroup>> groups_`（堆对象地址永恒稳定，vector 扩容仅搬运指针本身），或在节点中存 `TaskID` 下标而非裸指针（注意即使存下标，锁外解引用 `groups_[id]` 依然不安全，因此 `std::unique_ptr<TaskGroup>` 是最稳妥方案）。
2. **重复依赖死锁根因**：
   - 若传入 `deps = {id0, id0}`，不去重会使 `remaining_deps` 自增为 2。如果向 `dependents` 挂边时使用了去重集合（只挂一次），则 `id0` 完工时仅把 `remaining_deps` 减到 1，下游节点永远无法入队而死锁；反之若两边都不去重，也可能破坏其他统计不变量。
   - **修复**：在 `runAsyncWithDeps()` 中对 `deps.size() > 1` 统一去重后再统计 `remaining_deps` 并挂入 `dependents`。

</div>
</details>

---

### 自测题 3：为何同一份无锁自旋代码在 x86 笔记本 100% 通过，到了 AWS `c7g.4xlarge`（ARM64）却偶发算错？

某同学在 `TaskSystemParallelThreadPoolSpinning` 中写出了如下无锁发布逻辑，在自己的 Intel x86-64 电脑上连跑 100 次测试全过，但放到 AWS `c7g.4xlarge`（ARM64）上跑 `ping_pong_equal` 时偶发校验失败：

```cpp
// Main 线程发布批次
cur_runnable_ = runnable;
cur_total_tasks_ = num_total_tasks;
batch_ready_.store(true, std::memory_order_relaxed); // <-- 隐患所在！

// Worker 线程轮询
while (!batch_ready_.load(std::memory_order_relaxed)) {} // <-- 隐患所在！
// 随后直接读取 cur_runnable_ 与 cur_total_tasks_
```

请从硬件内存一致性模型（参考 [L15 内存一致性模型](../lec15-consistency/)）解释跨架构行为差异的根本原因。

<details class="problem-details">
<summary>展开架构级根因剖析</summary>
<div class="details-body" markdown="1">

1. **x86-64（TSO 强内存模型）的“掩护效应”**：x86 的 Total Store Order 硬件保证 **Store-Store 不会重排**、**Load-Load 不会重排**。因此即使源码写了 `memory_order_relaxed`（只要编译器不重排），x86 CPU 也不会把 `batch_ready_ = true` 越过前面的 `cur_runnable_` 写入提前暴露给其他核心，掩盖了代码本身的数据竞争缺陷。
2. **ARM64（Weak / Relaxed 弱内存模型）的真实暴露**：AWS `c7g.4xlarge` 采用 ARMv8.4 弱内存序处理器，允许无依赖的 **Store-Store 与 Load-Load 乱序可见**！使用 `memory_order_relaxed` 时，编译器不会生成 `stlr`（Store-Release）与 `ldar`（Load-Acquire）指令：
   - Main 核上 `batch_ready_ = true` 可能比 `cur_runnable_ = runnable` 更早刷新到共享缓存；
   - Worker 核甚至可能把 `cur_runnable_` 的读操作乱序推测执行到 `batch_ready_` 检查之前！结果 Worker 拿着上一批的旧 `runnable` 指针执行了新一轮任务，直接污染输出数组。
3. **正确做法**：任何通过标志位向另一线程发布非原子数据的协议，都必须使用 `memory_order_release`（发布方）与 `memory_order_acquire`（消费方）配对，或者直接用 `std::mutex` 保护临界区状态（`mutex::unlock` 与 `mutex::lock` 天然提供完整的 Release-Acquire 语义）。

</div>
</details>

---

### 自测题 4：深度推演——为何 Part B 异步版在 `math_operations_in_tight_for_loop_fewer_tasks` 上能大幅反超 Part A，而在 `math_operations_in_tight_for_loop` 上却几乎没有加速？

请结合 `tests/tests.h` 中的具体参数（提示：关注 `num_tasks` 与 `run_with_dependencies`）与 16 核机器的并行度上限进行定量解释。

<details class="problem-details">
<summary>展开定量分析解答</summary>
<div class="details-body" markdown="1">

对比 `tests/tests.h` 第 855–870 行的两项测试定义，答案一目了然：

1. **`math_operations_in_tight_for_loop`（`num_tasks = 16`，`run_with_dependencies = true`）**：
   - 在 Part A 同步版中，每批正好 16 个均匀任务，在 16 核上单批核心利用率已达 $16/16 = 100\%$；
   - 在 Part B 异步版中，第 $i$ 批**显式依赖**第 $i-1$ 批，构成一条深度为 2000 的严格串行链！因此任意时刻最多只有 1 个批次处于就绪态，Part B 无法挖掘跨批次并行度，反而要额外承担 2000 个 DAG 节点的依赖建图与解锁开销，因此不会明显快于 Part A（甚至需要靠 `deps.size() == 1` 快路径才能保住性能持平）。
2. **`math_operations_in_tight_for_loop_fewer_tasks`（`num_tasks = 9`，`run_with_dependencies = false`）**：
   - 在 Part A 同步版中，每批仅 9 个任务且存在硬屏障，16 核机器上最多同时运行 9 个核心，其余 7 个核心被迫空转，理论核心利用率上限仅为 $9/16 = \mathbf{56.25\%}$；
   - 在 Part B 异步版中，2000 个批次之间**无依赖**（`run_with_dependencies = false`），全部瞬间进入 `ready_queue_`！16 个工作线程可以跨批次无缝并行领取任务（例如 9 个核跑第 $k$ 批，其余 7 个核同时跑第 $k+1$ 批），核心利用率飙升至接近 **100%**，理论加速比接近 $16 / 9 \approx \mathbf{1.78\times}$！

这也正是工业界用 DAG 任务运行时取代同步 Bulk Launch 的核心工程动机——**用跨节点并行度填补单节点内并行度不足留下的硬件算力气泡**。

</div>
</details>
