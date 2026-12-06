本讲为 Stanford CS149（Fall 2025）第 5 讲《性能优化第一部分：工作分配与调度》（*Performance Optimization Part 1: Work Distribution and Scheduling*，全讲共 63 页幻灯片）的逐页全量中文精译与深度解析。本讲承接 [第 4 讲](../lec04-thoughtprocess/) 的并行程序四步设计流程（分解、分配、编排、映射）与 SPMD 网格求解器案例，结合 [编程作业 1](../lab-asst1/) 的实战经验，系统构建并行计算中的**负载均衡策略谱系**（静态分配、半静态分配、动态分配、任务粒度权衡、长任务优先调度、分布式工作队列与任务依赖图），随后深入剖析并行编程系统 **Cilk Plus** 的 **Fork-Join 抽象**及其**局部性感知的工作窃取调度器**（Locality-Aware Work-Stealing Scheduler）底层实现，包括双端队列设计、延续窃取策略、块描述符同步机制与贪心连接调度。

---

## 一、高性能并行编程的核心目标与首要准则（Slides 01–04）

### Slide 01 · 课程主题：性能优化第一部分——工作分配与调度

![Slide 01：Lecture 5 标题页——性能优化第一部分：工作分配与调度](/assets/slides/lec05/slide-01.jpg)

- **课程名称**：Parallel Computing（Stanford CS149, Fall 2025）
- **讲题**：Lecture 5: Performance Optimization Part 1: Work Distribution and Scheduling（第 5 讲：性能优化第一部分——工作分配与调度）
- **视觉彩蛋**：主标题中的 `Performance Optimization` 被一道醒目的红色删除线划掉，上方用红字标注了 **`( how to be l33t )`**（极客俚语，意为“如何写出真正精英级的高效并行代码”）。

---

### Slide 02 · 今日议程

![Slide 02：今日课程议程](/assets/slides/lec05/slide-02.jpg)

本讲内容涵盖三个核心板块：

1. **回顾并收尾第 4 讲**：完成 [第 4 讲](../lec04-thoughtprocess/) 中关于 SPMD 网格求解器（grid solver）应用的剩余幻灯片讨论；
2. **基本负载均衡技术**：系统介绍并行计算中的基础工作负载均衡（workload balancing）方法；
3. **深入剖析 Cilk 工作调度器**：细致拆解并行编程系统 **Cilk** 的底层工作调度器（work scheduler）设计与实现。

---

### Slide 03 · 面向高性能的编程：三大相互制约的核心目标

![Slide 03：面向高性能的编程与三大相互制约的核心目标](/assets/slides/lec05/slide-03.jpg)

- 优化并行程序的性能，本质上是一个围绕**分解**（decomposition）、**分配**（assignment）与**编排**（orchestration）不断迭代打磨决策的过程。
- **三大核心目标**（彼此之间往往相互制约、存在权衡）：
  - **均衡工作负载**（Balance workload onto available execution resources）：将计算任务均匀分布到所有可用的硬件执行资源上，避免处理器空闲；
  - **减少通信**（Reduce communication）：降低跨线程/跨核的数据传输与同步等待，以避免执行停顿（stalls）；
  - **降低额外开销**（Reduce extra work / overhead）：削减为了暴露更多并行度、管理任务分配、减少通信等目的而引入的额外计算与调度工作。
- 围绕这些目标的权衡，并行系统领域演化出了极其丰富的优化技术空间，本讲将系统展开探讨。

---

### Slide 04 · 高性能编程第一准则（TIP #1）

![Slide 04：高性能编程第一准则 TIP #1](/assets/slides/lec05/slide-04.jpg)

> **TIP #1（第一准则）**：永远先实现**最简单的方案**，然后通过**实测性能**来判断是否真的需要做更复杂的优化。
> （*Always implement the simplest solution first, then measure performance to determine if you need to do better.*）

这一工程准则贯穿全课程：更复杂的调度或优化机制往往伴随更高的代码复杂度与运行时管理开销，只有在性能剖析（profiling）证实简单方案存在瓶颈时，才应逐步引入更高级的优化手段。

---

## 二、负载均衡与任务分配策略谱系（Slides 05–13）

### Slide 05 · 均衡工作负载与 Amdahl 定律的瓶颈制约

![Slide 05：负载均衡示意与 P4 负载加倍导致的 50% 串行尾段](/assets/slides/lec05/slide-05.jpg)

- **理想状态**：在程序整个执行期间，所有处理器始终处于计算状态——它们同时开始执行，并在同一时刻完成各自承担的那部分工作。
- **核心警示**：即便是**很小程度的负载不均**，也会对并行程序所能达到的最大加速比施加严苛的上界约束。
- **图示剖析**（左侧为向下延伸的时间轴 `Time`，右侧并列展示 4 个处理器 $P_1, P_2, P_3, P_4$ 的执行时长蓝柱）：
  - $P_1, P_2, P_3$ 各自承担 1 份工作量，在同一时刻提前完工并随后进入空闲；
  - $P_4$ 承担了 **2 倍**于其他处理器的工作量（`P4 does 2x more work`），因此完成耗时也是其他处理器的 **2 倍**（`P4 takes 2x longer to complete`）；
  - 结果导致整个并行程序总运行时间中有 **50%** 退化为仅 $P_4$ 独自运行的串行尾段（`50% of parallel program's runtime is serial`）；
  - **注记**（联系第 4 讲 Amdahl 定律）：这段被迫串行化的工作量约占整个程序总工作量的 $1/5$（因为总工作量为 $1 + 1 + 1 + 2 = 5$ 份，尾段独跑部分为 $1$ 份），对应第 4 讲 Amdahl 定律公式中的串行比例 $S = 0.2$：

$$\text{Speedup}(P) \le \frac{1}{S + \frac{1 - S}{P}} = \frac{1}{0.2 + \frac{0.8}{4}} = 2.5\times$$

---

### Slide 06 · 静态分配（Static Assignment）

![Slide 06：静态分配概念与 PA1 Program 1（Mandelbrot）的三种静态分块示例](/assets/slides/lec05/slide-06.jpg)

- **定义**：工作到线程的分配方案**不依赖程序运行时的动态行为**。
  - **概念辨析**：静态分配并不意味着分配方案必须在**编译期**就硬编码写死——只要分配方案在工作总量和工作线程数确定之后即可一次性算出（也就是说，它可以依赖输入数据规模、线程数等运行时参数），就称为静态分配。（注：原幻灯片括号内有轻微笔误 `we call it static is the assignment...`，语义为 `if the assignment is determined...`。）
- **编程作业 1 程序 1 示例**（[PA1 Program 1](../lab-asst1/)，Mandelbrot 分形图像渲染）：
  - 目标是为每个线程分配等量的图像网格像素；学生们在作业中探索了将工作静态映射到 4 个工作线程 `T0`–`T3` 的多种不同方式。
  - **图示对比**（三幅 Mandelbrot 图像，红色水平分割线标识各线程负责的像素区域）：
    - **左图（等高连续大块划分）**：将图像均分为 4 条等高水平带分别交给 `T0, T1, T2, T3`。由于分形中心白色高迭代区集中在中间两条带，`T1` 和 `T2` 的工作量远大于 `T0` 和 `T3`，造成严重负载不均；
    - **中图（非等高调优划分）**：手工调整分界线，让 `T0` 和 `T3` 负责更宽的上下稀疏黑色区域，让 `T1` 和 `T2` 负责更窄的中间密集白色区域，以手工平衡负载；
    - **右图（细粒度交错循环划分）**：将图像切分为 12 条较细的水平条带，按 `T0, T1, T2, T3, T0, T1, T2, T3, T0, T1, T2, T3` 交错循环分配，使每个线程都均匀覆盖稀疏与密集区域。
- **静态分配的优点**：实现极其简单，执行分配在运行时几乎**零开销**（在此例中，为了实现分配所引入的额外计算仅仅是几条简单的数组下标算术运算）。

---

### Slide 07 · 静态分配何时适用？情形一：所有任务开销相同

![Slide 07：静态分配适用条件——12 个等开销任务均分给 4 个处理器](/assets/slides/lec05/slide-07.jpg)

- **核心前提**：当工作的**开销（执行时间）**和**工作总量**都是**可预测的**（predictable，原幻灯片特意加下划线强调）时，程序员就能预先设计出良好的分配方案。
- **最简单的情形**：预先已知所有工作单元都具有完全相同的计算开销。
- **图示解析**（左侧为向下延伸的 `Time` 轴，右侧 4 个处理器 `P1`–`P4` 下方各有 3 个等高深蓝矩形块）：
  - 在上述示例中，共有 **12 个任务**，且事先已知每个任务的开销完全相同；
  - **静态分配策略**：直接静态地为 4 个处理器各分配 **3 个任务**，所有处理器便能同步完工，实现完美负载均衡。

---

### Slide 08 · 静态分配何时适用？情形二：任务开销不等但可预测或统计特性可预测

![Slide 08：静态分配适用条件——任务开销不等但可预测或统计均值可预测](/assets/slides/lec05/slide-08.jpg)

- **适用范围扩展**：
  - 当工作量可预测，但**并非所有作业都具有相同开销**时（见下图示例）；
  - 当执行时间的**统计特性可预测**时（例如各个任务的平均开销相同）。
- **图示解析**：
  - 图中将 4 个处理器 `P1`–`P4` 用竖线隔开，每个处理器顶部并排绘制了 4 个深蓝色竖条，高度各不相同，代表单个作业参差不齐的计算耗时；
  - 深蓝竖条背后的浅蓝色背景块则按白色横线分段堆叠，直观展示出这 4 个作业串联执行后的**累计总耗时**；
  - 尽管单个作业长短不一，但 4 个处理器的浅蓝累计总高度非常接近。正如底部注释所示：当作业开销不等但已知（或统计均值一致）时，为各处理器分配等量的任务即可在平均意义上保证良好的负载均衡（*Jobs have unequal, but known cost: assign equal number of tasks to processors to ensure good load balance (on average)*）。

---

### Slide 09 · 课堂思考：PA1 Program 1（Mandelbrot）

![Slide 09：PA1 Program 1 Mandelbrot 图像与静态分配思考题](/assets/slides/lec05/slide-09.jpg)

- **示例来源**：编程作业 1 程序 1（Example from programming assignment 1, prog 1）。左侧展示完整的 Mandelbrot 集合灰度图（白色内部区域迭代次数极高，外围黑色区域极快发散退出）。
- **课堂思考题**：为什么静态分配能够为这个问题给出一个很好的解决方案？
  - *Why was it possible for static assignment to yield a good solution to this problem?*
- **解析要点**：尽管单个像素的迭代次数无法在计算前精确获知，但图像中相邻像素行之间的计算开销具有强烈的**空间连续性**（且图像具有明显的几何对称性）。只要采用**细粒度的交错静态划分**（例如按行或按细条带循环分配给各线程），每个线程都会按近乎一致的比例分摊到白色高开销区与黑色低开销区，使得各线程累计总工作量的统计期望高度一致，从而在几乎零调度开销的前提下达到接近线性的加速比。

---

### Slide 10 · “半静态”分配（“Semi-static” Assignment）

![Slide 10：半静态分配原理及粒子模拟与自适应网格示例](/assets/slides/lec05/slide-10.jpg)

- **适用特征**：工作的开销在**近期未来**（near-term future）内是可预测的。
  - **核心思想**：近期过去（recent past）是预测近期未来的可靠依据。
- **执行机制**：应用程序周期性地对自身运行状态进行性能剖析（profiling），并据此重新调整工作分配；在相邻两次重调整之间的时间窗口内，工作分配保持“静态”不变。
- **两大经典应用示例**：
  - **左图——粒子模拟**（Particle simulation）：图中展示了基于四叉树（quadtree）的空间划分，粒子密集的区域被递归细分为更小的网格单元。随着粒子在模拟过程中不断移动，系统周期性地将粒子重新分配给各工作线程；只要粒子移动速度较慢，重分配就不需要频繁进行。
  - **右图——自适应网格**（Adaptive mesh，图片来源：`http://typhon.sourceforge.net/spip/spip.php?article22`）：图中展示了绕多段机翼流场的非结构化三角形网格，并用浅紫蓝、深蓝、亮红、浅粉四种颜色区域标识不同网格单元到工作线程的分配（右上角红箭头标注：`Colored regions denote assignment of mesh cels to workers`，保留原图拼写）。随着物体移动或流场变化，网格疏密会动态演化，但演化较为缓慢，因此定期重划分即可长期保持负载均衡。

---

### Slide 11 · 动态分配（Dynamic Assignment）：共享计数器素性测试

![Slide 11：动态分配概念与串行/并行素性测试代码对比](/assets/slides/lec05/slide-11.jpg)

- **核心定义**：程序在**运行时动态决定**工作分配，以确保负载分布均匀——适用于**单个任务的执行时间或任务总数未知、不可预测**的场景。
- **左栏：串行程序**（各循环迭代彼此独立，*Sequential program (independent loop iterations)*）：

```cpp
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

> 注：原幻灯片左栏声明数组名为 `prime` 而循环体内写为 `is_prime[i]`，此处忠实保留原稿写法。

- **右栏：并行程序**（多线程 SPMD 执行，*Parallel program (SPMD execution by multiple threads)*）：

```cpp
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

- **图示红框批注**：右栏代码中红字标出的三行临界区（`lock(counter_lock); i = counter++; unlock(counter_lock);`）被一条红色括号引出，标注为 **`atomic_incr(counter);`**——说明在实际高性能实现中，这段加锁自增完全可以用一条硬件原子递增指令来替代，以显著降低同步开销。

---

### Slide 12 · 基于共享工作队列的动态分配

![Slide 12：使用共享工作队列实现动态任务分配的架构示意图](/assets/slides/lec05/slide-12.jpg)

将上一页的“共享计数器”推广为更通用的**共享工作队列**（Shared Work Queue）模型：

- **子问题**（Sub-problems，亦称“任务 / tasks”或“工作 / work”）：图示顶部为一排长短不一的灰色圆角矩形，表示大小与耗时各异的待处理子问题，通过向下箭头放入队列；
- **共享工作队列**（Shared work queue）：图中居中的竖直队列槽，维护一份待完成工作的清单（目前暂且假设每一份工作之间彼此独立）；
- **工作线程**（Worker threads，图示底部的虚线方框 `T1, T2, T3, T4`，通过分叉箭头与共享队列相连）：
  - 不断从共享工作队列中**拉取**（pull）待处理数据/任务来执行；
  - 若执行过程中生成了新的子问题，则将新工作**推入**（push）该共享队列中。

---

### Slide 13 · 课堂思考：PA1 Program 3（ISPC Tasks）

![Slide 13：PA1 Program 3 Mandelbrot 图像与 ISPC 多任务划分思考题](/assets/slides/lec05/slide-13.jpg)

- **示例来源**：编程作业 1 程序 3（Example from programming assignment 1, prog 3）。左侧同样展示 Mandelbrot 集合渲染图。
- **课堂思考题**：为什么把问题拆分成**许多**（many）ISPC 任务（ISPC tasks）能够显著提升性能？
  - *Why did breaking the problem up into many ISPC tasks improve performance?*
- **解析要点**：ISPC 任务调度器底层采用**工作队列驱动的动态分配**。如果只启动与 CPU 核心数相同数量的粗粒度任务（例如 8 个大条带），一旦某个核心分到图像中间最耗时的白色区域，其余核心提前完工后无事可做，就会出现严重的尾段长尾（load imbalance）；而将图像切分为远多于核心数的细粒度任务（例如 64 个或更多任务）放入队列后，完成较快（稀疏黑区）的线程会立刻从队列中领取下一个任务继续计算，自动摊平各核心的完工时间。

---

## 三、任务粒度权衡、长任务优先调度与分布式工作队列（Slides 14–22）

### Slide 14 · 什么构成一份“工作”？细粒度划分的潜在瓶颈

![Slide 14：细粒度任务划分代码与临界区串行开销时间轴示意](/assets/slides/lec05/slide-14.jpg)

- **核心问题**：上一页的动态分配实现存在什么潜在的性能问题？（*What is a potential performance problem with this implementation?*）
- **左侧代码**（细粒度划分，1 个“任务” = 1 个数组元素）：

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

> 注：原幻灯片此处将 `x` 的类型写作 `float*`、数组名声明为 `prime` 而赋值写作 `is_prime[i]`，此处按原图忠实转录。

- **细粒度划分的利弊**（*Fine granularity partitioning: 1 "task" = 1 element*）：
  - **优势**：很可能获得**良好的**（*good*，原图加下划线）工作负载均衡（因为存在大量小任务）；
  - **隐患**：可能导致**高昂的**（*high*，原图加下划线）同步开销——所有线程在临界区（critical section）处被迫串行化。
- **右侧时间轴图示剖析**：
  - 竖直堆叠的深蓝横条表示各个任务的实际计算时间（最顶部标注为 `Time in task 0`），而深蓝横条之间的**白色间隙**表示线程进入临界区领取任务的耗时（`Time in critical section`）；
  - 图旁醒目批注指出两点：
    1. **这是串行程序中根本不存在的额外开销**（*This is overhead that does not exist in serial program*）；
    2. **而且它是严格串行执行的**（*And.. it's serial execution (recall Amdahl's Law)*，回想 Amdahl 定律的瓶颈效应）。
- **追问**：那么……这到底**是不是**一个问题呢？（*So... IS IT a problem?*）——答案取决于单次任务计算耗时（蓝条厚度）与临界区同步耗时（白隙厚度）之间的相对比例！如果 `test_primality` 本身极其耗时（蓝条极厚），白隙占比微不足道；但如果单个任务很短，高频进出临界区就会彻底拖垮扩展性。

---

### Slide 15 · 增大任务粒度（Increasing Task Granularity）

![Slide 15：增大任务粒度为 10 个元素后的代码修改与时间轴对比](/assets/slides/lec05/slide-15.jpg)

- **优化思路**：把每次加锁领取的步长从 1 增大到 `GRANULARITY = 10`（粗粒度划分，1 个“任务” = 10 个元素）。
- **左侧代码**（红字高亮处为关键改动）：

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

> 注：原幻灯片内层循环体误将下标 `j` 写成了 `i`（`is_prime[i] = test_primality(x[i])`），实际编写代码时应使用循环变量 `j`（`is_prime[j] = test_primality(x[j])`）。

- **效果总结**：
  - **粗粒度划分**（*Coarse granularity partitioning: 1 "task" = 10 elements*）；
  - **同步开销显著降低**（进入临界区的次数减少了 **10 倍**，*Critical section entered 10 times less*）。
- **右侧时间轴图示剖析**：与 Slide 14 形成鲜明对比——每个深蓝块（如顶部标注的 `Time in task 0`）高度大幅加厚，而白色临界区间隙（`Time in critical section`）的总出现次数锐减为原来的 $1/10$，串行同步开销在总耗时中的占比被大幅稀释。

---

### Slide 16 · 选择合适的任务粒度（Choosing Task Size）

![Slide 16：选择任务粒度的双向权衡原则](/assets/slides/lec05/slide-16.jpg)

任务粒度的选择本质上是一场**双向权衡**：

- **倾向细粒度的动力**：让任务总数*远多于处理器数量是非常有益的（大量小任务能通过动态分配实现良好的负载均衡）——这促使我们采用**小粒度任务**（small granularity tasks）；
- **倾向粗粒度的动力**：但同时又希望任务数量尽可能少，以最小化管理任务分配与同步的额外开销——这促使我们采用**大粒度任务**（large granularity tasks）；
- **没有放之四海而皆准的常数**：理想的任务粒度取决于诸多因素——这也是本课程一贯的主题：**你必须了解你的工作负载，也必须了解你的机器**（*Common theme in this course: must know your workload, and your machine*）。

> 脚注 `*`：*I had to pick a term for a piece of work. I'm not specifically referring to ISPC tasks.*（我必须选一个词来指代一份工作单元，这里的“tasks”并非特指 ISPC 中的 task 概念。）

---

### Slide 17 · 更聪明的任务调度：动态队列中的长尾陷阱

![Slide 17：16 个不同耗时的任务，其中最后一个任务极长](/assets/slides/lec05/slide-17.jpg)

- **设定场景**：考虑通过一个共享工作队列进行动态调度。
- **图示说明**：时间轴 `Time` 向下延伸，水平排列着 **16 个待调度任务**（`16 Tasks`），每个深蓝竖条的长度代表该任务的执行时间。前 15 个任务均为短/中耗时任务，而排在最右侧的第 16 个任务是一根**异常漫长的巨型长条**（约比其他任务长 4–5 倍）。
- **思考题**：如果系统按照**从左到右**的顺序把这些任务依次派发给工作线程，会发生什么？
  - *What happens if the system assigns these tasks to workers in left-to-right order?*

---

### Slide 18 · 长任务最后执行的后果与拆分思路

![Slide 18：长任务最后调度导致 P4 拖尾严重失衡与细拆方案分析](/assets/slides/lec05/slide-18.jpg)

- **后果**：如果调度器把最长的任务留到最后才运行，就会引发严重的**负载不均**（*What happens if scheduler runs the long task last? Potential for load imbalance!*）。
- **图示剖析**（4 个处理器 `P1`–`P4`，时间轴向下，底部虚线标记为 `Done!`）：
  - `P1`、`P2`、`P3` 各自执行完 4 个短/中任务后便早早完工；
  - `P4` 在完成 3 个短任务之后，领到了队列末尾那个巨型长任务，独自向下运行了很长一段时间才抵达 `Done!` 线，期间 `P1`–`P3` 全部干等空转。
- **一种可能的解法**：将工作划分为**更多、更小的任务**（*Divide work into a larger number of smaller tasks*）：
  - 期望这样做能让那根“最长木杆 / 瓶颈长任务”（the "long pole"）相对于总执行时间变得更短；
  - **局限 1**：可能会增加同步与调度管理开销；
  - **局限 2**：有时根本无法拆分（也许那个长任务在算法本质上就是串行的，*perhaps long task is fundamentally sequential*）。

---

### Slide 19 · 更聪明的调度策略：长任务优先（LPT）

![Slide 19：长任务优先调度大幅压缩尾部余量，四个处理器几乎同时完工](/assets/slides/lec05/slide-19.jpg)

- **核心策略**：**优先调度长任务**，以压缩计算末尾的参差“尾差”（*Schedule long task first to reduce "slop" at end of computation*）。
- **图示剖析**（同样的 16 个任务在 `P1`–`P4` 上调度）：
  - `P4` 一开始就立刻领走了那个巨型长任务，并在其完成后又补做 1 个短任务（共 2 个任务）；
  - 与此同时，`P1` 完成 5 个任务、`P2` 完成 4 个任务、`P3` 完成 5 个任务；
  - 4 个处理器几乎在同一时刻整齐触达 `Done!` 虚线，尾部空闲浪费大幅消除！
- **策略特性**（*Another solution: smarter scheduling — Schedule long tasks first*）：
  - 执行长任务的线程虽然完成的任务**个数更少**，但它承担的**总工作量**与其他线程大致相当；
  - **前提条件**：需要具备一定的关于工作负载的先验知识（即任务开销需具有某种程度的可预测性，*some predictability of cost*）。

---

### Slide 20 · 使用分布式队列降低同步开销与工作窃取初探

![Slide 20：每线程私有工作队列与空闲线程跨队列窃取（Steal!）示意图](/assets/slides/lec05/slide-20.jpg)

- **优化动机**：使用**分布式工作队列**（distributed queues），避免所有工作线程都在同一个全局共享队列上争抢锁并发生串行同步（*avoid need for all workers to synchronize on single work queue*）。
- **架构图示剖析**：
  - 顶部是一组大小不一的子问题（*Subproblems, a.k.a. "tasks", "work to do"*），分别分发进入中部的一组队列；
  - **工作队列集合**（*Set of work queues*）：通常为**每个工作线程配置一个专属队列**（图示中 4 个独立队列分别对应 `T1, T2, T3, T4`）；
  - **工作线程行为规则**：
    - 平时只从**自己的**工作队列中拉取任务（`Pull data from OWN work queue`）；
    - 生成新任务时也只推入**自己的**工作队列（`Push new work to OWN work queue`）；
    - **红字核心机制**：当本地工作队列为空时（`When local work queue is empty...`），从其他线程的工作队列中**窃取**（`STEAL`）工作！图中用一根醒目的红色箭头标注 `Steal!`，展示了本地队列已空的 `T2` 从 `T1` 的队列中偷取任务的过程。

---

### Slide 21 · 任务队列中的工作不必彼此独立：任务依赖图（DAG）

![Slide 21：带显式依赖关系的任务管理系统与任务依赖有向无环图](/assets/slides/lec05/slide-21.jpg)

- **突破独立性假设**：任务队列中的各个任务**未必相互独立**（*Work in task queues need not be independent*）。
- **图示剖析**：
  - 左上角图例标明：红色虚线箭头代表**应用程序显式指定的依赖关系**（`= application-specified dependency`）；
  - 右上方方框表示**任务管理系统**（*Task management system: Scheduler manages dependencies between tasks*），框内展示了一组任务有向无环图（DAG）：例如左侧 2 个任务的串行链、中间 1 驱 1 再分叉为 2 的树状依赖、以及右侧 2 个前置任务汇聚为 1 个任务再流向后续任务的汇合结构；
  - 只有当一个任务的全部前置依赖都已满足后，调度器才会将其派发给底部的工作线程 `T1`–`T4`。
- **关键规则**：
  - 一个任务在其所有依赖项都满足之前，不能被分配给工作线程执行；
  - 工作线程可以向任务系统提交新任务，并可选择性地附带显式依赖声明。
- **底部伪代码 API 示例**：

```cpp
foo_handle = enqueue_task(foo);               // enqueue task foo (independent of all prior tasks)
bar_handle = enqueue_task(bar, foo_handle);   // enqueue task bar, cannot run until foo is complete
```

---

### Slide 22 · 负载均衡部分小结

![Slide 22：工作负载均衡挑战与静/动态分配连续谱总结](/assets/slides/lec05/slide-22.jpg)

- **核心挑战：实现良好的工作负载均衡**：
  - 希望所有处理器在全部时间里都在干活（否则硬件资源就被白白闲置！）；
  - 但同时希望以**低成本**达成这种均衡：
    - 最小化计算管理开销（如调度与任务分配逻辑本身）；
    - 最小化同步开销（锁争用、原子操作、跨核通信）。
- **静态分配 vs. 动态分配**：
  - 实际上这并不是一个非此即彼的二选一问题，而是一个**连续的选择谱系**（a continuum of choices）；
  - 应尽可能利用关于工作负载的先验知识（up-front knowledge），以同时降低负载不均和任务管理/同步开销——在极端理想情况下，如果系统事先掌握关于工作负载的一切信息，就应当直接使用完全静态分配。

---

## 四、Fork-Join 并行编程模式与 Cilk Plus 抽象（Slides 23–32）

### Slide 23 · 章节过渡：调度 Fork-Join 并行

![Slide 23：章节标题页——调度 Fork-Join 并行](/assets/slides/lec05/slide-23.jpg)

本页为下半讲的章节标题页：**调度 Fork-Join 并行**（*Scheduling fork-join parallelism*）。接下来我们将先梳理常见并行编程模式，再聚焦分治算法与 Cilk Plus 的 Fork-Join 模型及其运行时调度器。

---

### Slide 24 · 常见并行编程模式（一）：数据并行

![Slide 24：数据并行模式示意及五种主流系统语法示例](/assets/slides/lec05/slide-24.jpg)

- **数据并行**（Data parallelism）：对大量数据元素执行相同的操作序列（*Perform same sequence of operations on many data elements*）。
- **右侧示意图**：上方一行 10 个蓝色方块（输入数组 `A` 的各个元素）经过统一的灰色处理框 `foo()` 后，映射为下方一行 10 个绿色方块（输出数组 `B` 的对应元素）。
- **左侧五种代表性编程语法示例**：

```cpp
// ISPC foreach
foreach (i=0 ... N) {
    B[i] = foo(A[i]);
}

// ISPC bulk task launch
launch[numTasks] myFooTask(A, B);

// using higher-order function 'map'
map(foo, A, B);

// openMP parallel for
#pragma omp parallel for
for (int i=0; i<N; i++) {
    B[i] = foo(A[i]);
}

// bulk CUDA thread launch (GPU programming, in a future lecture)
foo<<<numBlocks, threadsPerBlock>>>(A, B);
```

---

### Slide 25 · 常见并行编程模式（二）：使用线程显式管理并行

![Slide 25：使用 C++ std::thread 显式创建与回收线程的并行模式](/assets/slides/lec05/slide-25.jpg)

- **使用线程显式管理并行**（Explicit management of parallelism with threads）：为每个硬件执行单元（或按所需的并发度）手动创建一个线程。
- **代码示例**（使用 C++ 标准线程库 `std::thread` 的类 C 风格代码）：

```cpp
float* A;
float* B;

// initialize arrays A and B here

void myFunction(float* A, float* B { ... }

std::thread thread[NUM_HW_EXEC_CONTEXTS];

for (int i=0; i<NUM_HW_EXEC_CONTEXTS; i++) {
    thread[i] = std::thread(myFunction, A, B);
}

for (int i=0; i<num_cores; i++) {
    thread[i].join();
}
```

> 注：原幻灯片在函数参数列表处漏掉了右括号 `)`，且下方 `join` 循环上界写作 `num_cores` 而非 `NUM_HW_EXEC_CONTEXTS`，此处忠实保留原稿。

---

### Slide 26 · 考察分治算法（Divide-and-Conquer）：快速排序

![Slide 26：快速排序递归代码中的独立工作与二叉树依赖结构](/assets/slides/lec05/slide-26.jpg)

并非所有并行程序都天然适合扁平的数据并行或固定数量的顶层线程——考虑经典的**分治算法**（divide-and-conquer algorithms），以**快速排序**（Quick sort）为例：

- **左侧代码**：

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

> 注：原幻灯片第二条递归调用误将参数 `end` 写作 `last`，此处忠实保留原稿。

- **红色框标注**：两个递归调用 `quick_sort(begin, middle);` 与 `quick_sort(middle+1, last);` 被红框圈出，并由红色箭头指向 **`independent work!`**（彼此完全独立的工作！）。
- **右侧依赖树**（`Dependencies`）：展示了一棵自顶向下的二叉树——顶层 `quick_sort` 完成划分后派生出 2 个独立的 `quick_sort` 子任务，接着继续一分为二生成 4 个 `qs` 子任务、8 个更小叶子子任务，呈现出动态生长的树状并发结构。

---

### Slide 27 · Fork-Join 模式与 Cilk Plus 语言原语

![Slide 27：Fork-Join 并行模式及 Cilk Plus 的 cilk_spawn 与 cilk_sync 语义](/assets/slides/lec05/slide-27.jpg)

- **核心价值**：Fork-Join 模式是表达分治算法内在独立并行工作的自然方式。
- **本讲代码语言**：采用 **Cilk Plus**。
  - C++ 语言扩展；
  - 最初由 MIT 开发，现已演进为开放标准（曾被 GCC、Intel ICC 等主流编译器支持）。
- **两大核心关键字原语**：
  1. **`cilk_spawn foo(args);`** —— 红字标注为 **“fork”（创建新的逻辑控制流线程，create new logical thread of control）**
     - **语义**：调用 `foo`，但与普通函数调用不同，**调用方可以与 `foo` 的执行异步并发继续向下运行**（*caller may continue executing asynchronously with execution of `foo`*，原图在 `may continue executing asynchronously` 下加了下划线强调）。
  2. **`cilk_sync;`** —— 红字标注为 **“join”**
     - **语义**：等待当前函数所派生的**所有**调用全部完成后才返回（即与已派生的子调用“同步汇合”，*"sync up" with the spawned calls*）。
     - **重要隐式规则**：在每一个包含 `cilk_spawn` 的函数末尾，都存在一条**隐式的 `cilk_sync`**。其推论是：**当任何一个 Cilk 函数返回时，与该函数关联的所有派生工作必定已经全部完成**。

---

### Slide 28 · 对比基线：C 语言中的普通函数调用与返回

![Slide 28：C 语言普通函数调用返回的控制流语义](/assets/slides/lec05/slide-28.jpg)

为了更清晰地理解 `cilk_spawn` 的控制流分叉，先回顾 C（以及许多其他编程语言，见脚注 `* And many other languages`）中普通函数调用与返回的语义：

- **左侧代码**：

```c
void my_func() {
    // calling function (part A)

    foo();
    bar();

    // calling function (part B)
}
```

- **普通函数调用语义**：
  - 控制权转移到被调用函数（线程转而执行被调用函数的指令）；
  - 当被调用函数返回时，控制权交还给调用方（线程恢复执行调用方的后续指令）。
- **右侧控制流图**（`my_func()`）：一条严格单一的垂直主线，依次串联绿色节点 `part A` $\to$ 灰色节点 `foo()` $\to$ 灰色节点 `bar()` $\to$ 绿色节点 `part B` $\to$ 结束返回。

---

### Slide 29 · Cilk Plus 基础示例与执行有向无环图

![Slide 29：三组 Cilk Plus 基础示例及其对应的 Fork-Join 执行图](/assets/slides/lec05/slide-29.jpg)

本页并列对比了三段 Cilk Plus 代码及其右侧对应的 Fork-Join 执行图（黑色圆点代表分叉 `fork` 与汇合 `join` 节点）：

1. **示例 1（1 次派生）**：`foo()` 与 `bar()` 可并行执行。

```cpp
// foo() and bar() may run in parallel
cilk_spawn foo();
bar();
cilk_sync;
```

右侧图示：主干流分叉出一条支线运行 `foo()`，主干流自身直接运行 `bar()`，随后两条路径在 `cilk_sync` 节点汇合。

2. **示例 2（2 次派生——多余的 spawn）**：`foo()` 与 `bar()` 同样可并行执行。

```cpp
// foo() and bar() may run in parallel
cilk_spawn foo();
cilk_spawn bar();
cilk_sync;
```

右侧图示：主干流连续分叉出两条支线分别运行 `foo()` 和 `bar()`，而主干流自身只剩一个空白灰框（无事可做，直接走到 `cilk_sync`）。文字注释提醒：**与示例 1 暴露的独立工作量完全相同，但可能引入更高的运行时开销**（因为执行了两次 `spawn` 而非一次）。

3. **示例 3（3 次派生 + 主干执行第 4 项）**：`foo`、`bar`、`fizz`、`buzz` 四者均可并行执行。

```cpp
// foo, bar, fizz, buzz, may run in parallel
cilk_spawn foo();
cilk_spawn bar();
cilk_spawn fizz();
buzz();
cilk_sync;
```

右侧图示：主干流依次分叉出三条支线运行 `foo()`、`bar()`、`fizz()`，主干流自身执行 `buzz()`，四路并发工作在 `cilk_sync` 处统一汇合。

---

### Slide 30 · 抽象与实现分离（Abstraction vs. Implementation）

![Slide 30：cilk_spawn 的宽松并发语义与 cilk_sync 的调度约束](/assets/slides/lec05/slide-30.jpg)

- **关键洞察**：`cilk_spawn` 这一抽象**并没有规定**被派生调用究竟**如何**或**何时**被调度执行。
  - 它仅仅表达：被派生调用**可以**（*may*，原图特别加下划线）与调用方以及调用方派生的其他调用**并发运行**；
  - **课堂思考题**：如果某个 Cilk 实现把 `cilk_spawn foo()` 完全按普通串行函数调用 `foo()` 来执行，这个实现是**正确的**吗？
    - **答案**：**完全正确**！因为 `cilk_spawn` 只承诺了“允许并发（may）”，并未强制“必须并发（must）”。将所有 `cilk_spawn` 关键字直接删去后得到的串行程序（称为 Cilk 程序的串行化简 / serial elision），本身就是完全符合语义的合法执行。
- **硬性调度约束来自 `cilk_sync`**：
  - 所有已派生的调用**必须全部完成**，`cilk_sync` 才能返回。

---

### Slide 31 · 用 Cilk Plus 编写并行快速排序

![Slide 31：Cilk Plus 并行快速排序代码、串行阈值裁剪与嵌套 Fork-Join 图](/assets/slides/lec05/slide-31.jpg)

- **左侧代码**（红字高亮处为引入的两个核心并行化改动）：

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

- **红色引线批注**（指向 `if (begin >= end - PARALLEL_CUTOFF)`）：当子问题规模足够小时，直接回退到**串行排序**（`std::sort`），因为此时 `cilk_spawn` 的调度管理开销会超过潜在并行化带来的收益（*Sort sequentially if problem size is sufficiently small (overhead of spawn trumps benefits of potential parallelization)*）。同时注意函数结尾无需手写 `cilk_sync`，因为 Cilk 会在函数返回前自动执行隐式 `cilk_sync`。
- **右侧嵌套 Fork-Join 图示**：顶层执行 `part()` 划分后分叉出两个大灰框 `quick_sort()`；每个灰框内部又执行 `part()` 并继续递归分叉出两层嵌套灰框，直至子数组长度低于阈值，在最底层并发执行 8 个叶节点 `std::sort()`，再逐层向上通过隐式 `cilk_sync` 汇合返回。

---

### Slide 32 · 编写 Fork-Join 程序的经验法则与并行松弛度

![Slide 32：编写 Fork-Join 程序的经验法则与 Parallel Slack 概念](/assets/slides/lec05/slide-32.jpg)

- **核心思想**：使用 `cilk_spawn` 将程序中的独立工作（潜在并行度）暴露给运行时系统。
- **回顾并行编程的三大经验法则**（原幻灯片对三个关键短语加了下划线）：
  1. **至少需要与机器并行执行能力相当的工作量**（*at least as much work*）：程序派生的独立工作量至少应当足以填满整台机器的处理资源；
  2. **需要比执行能力更多的独立工作**（*more independent work*）：这样才能让调度器把所有工作均匀平衡到各个核心上；
     - **并行松弛度**（“parallel slack”）= 独立工作量与机器并行执行能力之比（工程实践中，**大约 8 倍**是一个不错的经验比例）；
  3. **但不能多到过头**（*not too much independent work*）：否则单个任务的粒度会过小（过大的松弛度会带来沉重的细粒度任务管理开销）。

---

## 五、Cilk 运行时调度器：工作窃取与延续优先策略（Slides 33–50）

### Slide 33 · 调度 Fork-Join 程序：朴素 pthread 方案的缺陷

![Slide 33：为每次 cilk_spawn 创建 pthread 的朴素调度器及其四大性能瓶颈](/assets/slides/lec05/slide-33.jpg)

- **反面教材——考虑一个极其简单的调度器**：
  - 每遇到一次 `cilk_spawn`，就调用 `pthread_create` 启动一个全新的操作系统线程；
  - 将 `cilk_sync` 翻译为对应的 `pthread_join` 调用。
- **潜在的性能灾难**：
  - **重量级派生操作**（Heavyweight spawn operation）：创建 OS 线程涉及内核陷入、栈空间分配与调度器登记，开销高达数万个时钟周期；
  - **并发活跃线程数远超处理器核心数**：
    - 引发频繁的操作系统**上下文切换开销**（Context switching overhead）；
    - 导致**工作集（working set）远大于必要规模**，缓存局部性（cache locality）急剧恶化。
- **红字转折提示**：接下来，我们将深入剖析 **Cilk 运行时系统的真正实现方式**（*Note: now we are going to talk about the implementation of Cilk*）。

---

### Slide 34 · 工作线程池（Pool of Worker Threads）

![Slide 34：Cilk Plus 运行时的固定规模工作线程池与主循环示意](/assets/slides/lec05/slide-34.jpg)

- **核心机制**：Cilk Plus 运行时在底层维护一个**工作线程池**（pool of worker threads）。
  - **心智模型**：可以认为所有工作线程都在应用程序启动时就已预先创建完毕*；
  - **线程数量**：严格等于这台机器上的**硬件执行上下文数量**（execution contexts）。
- **图示与代码示例**：
  - 左侧 8 个圆角方框展示了 `Thread 0` 至 `Thread 7`——“示例：为我那台支持超线程（Hyper-Threading）的四核笔记本电脑创建的 8 线程工作池”（*Example: Eight thread worker pool for my quad-core laptop with Hyper-Threading*）；
  - 右侧给出了每个工作线程不断运行的调度主循环：

```cpp
while (work_exists()) {
    work = get_new_work();
    work.run();
}
```

> 脚注 `*`：这样理解完全没问题，但在真实工程实现中，运行时系统通常会采取惰性策略（lazy），等到程序**第一次**执行 `cilk_spawn` 时才真正初始化工作线程池（这是一种很常见的实现手法，ISPC 对运行 ISPC tasks 的工作线程池也采用同样策略）。

---

### Slide 35 · 剖析 Spawn 时刻：派生子任务与延续

![Slide 35：cilk_spawn 时刻的子任务（spawned child）与延续（continuation）划分](/assets/slides/lec05/slide-35.jpg)

从 `foo()` 被派生的那一刻起，考察如下代码的执行：

```cpp
cilk_spawn foo();
bar();
cilk_sync;
```

- **红框解剖**（右侧配以 `bar()` 与 `foo()` 的 Fork-Join 执行图，虚线箭头指向 `fork` 节点）：
  - **派生子任务**（`spawned child`）：红框圈出的 `foo()`；
  - **延续**（`continuation`，即调用方函数剩余未执行的部分）：红框圈出的 `bar(); cilk_sync;` 及其后继逻辑。
- **核心分配问题**：面对底部所示的 `Thread 0` 和 `Thread 1`，`foo()` 和 `bar()` 究竟应该分别交由哪个线程执行？
  - *Assignment question: what threads should `foo()` and `bar()` be executed by?*

---

### Slide 36 · 先看串行实现：隐式保存在调用栈中的延续

![Slide 36：串行调用优先运行子任务 foo()，延续 bar() 隐式位于调用栈中](/assets/slides/lec05/slide-36.jpg)

- **串行实现思路**：**先运行子任务**……直接通过普通函数调用执行（*Run child first... via a regular function call*）。
  - 当前线程先运行 `foo()`，从 `foo()` 返回后再接着运行 `bar()`；
  - 此时，“延续（continuation）”被**隐式地保存**在线程自己的调用栈中。
- **图示解析**：
  - 左侧 `Thread 0` 正在执行 `Executing foo()...`，其内部的传统线程调用栈（`Traditional thread call stack`）中压着返回栈帧 `bar()`，指示从 `foo()` 返回后下一步应执行 `bar()`；
  - 右侧 `Thread 1` 此时处于空闲状态。幻灯片顺势抛出启发式追问：**如果在 `Thread 0` 执行 `foo()` 的过程中，`Thread 1` 恰好闲下来了呢？此时 `Thread 1` 完全可以顺手把 `bar()` 给做了！**

---

### Slide 37 · 每线程工作队列存储“待办工作”

![Slide 37：到达 cilk_spawn foo() 时，Thread 0 将延续 bar() 压入本地工作队列并直接执行 foo()](/assets/slides/lec05/slide-37.jpg)

为了让空闲的 `Thread 1` 能够发现并接手 `bar()`，运行时为每个工作线程配备了一个**专属工作队列**（per-thread work queue），用来显式暴露“待做的工作”：

- **核心规则**：当线程执行到 `cilk_spawn foo()` 时，将**延续**（continuation，即 `bar()`）放入自己的工作队列中，然后自己立刻开始执行 `foo()`。
- **图示状态**：
  - `Thread 0` 正在 `Executing foo()...`（并标出其内部的线程调用栈 `Thread call stack`），其上方的 `Thread 0 work queue` 底部槽位存放着红字标记的 **`bar()`**；
  - `Thread 1` 上方的 `Thread 1 work queue` 显示红字 **`Empty!`**（队列为空）。

---

### Slide 38 · 空闲线程从忙碌线程“窃取”工作（第 1 步：窥探）

![Slide 38：工作窃取第 1 步——空闲的 Thread 1 查看 Thread 0 的工作队列](/assets/slides/lec05/slide-38.jpg)

- **前提**：如果 `Thread 1` 进入空闲状态（即它自己的工作队列里没有任何任务），它就会去查看 `Thread 0` 的工作队列，寻找可做的工作。
- **图示状态（步骤 1）**：一根红色长箭头从 `Thread 1` 指向 `Thread 0 work queue` 中的 `bar()`，红字标注：**`1. Idle thread looks in busy thread's queue for work`**（空闲线程在忙碌线程的队列中查找工作）。此时 `Thread 0` 仍在 `Executing foo()...`。

---

### Slide 39 · 空闲线程从忙碌线程“窃取”工作（第 2 步：迁移）

![Slide 39：工作窃取第 2 步——Thread 1 将 bar() 从 Thread 0 队列移至自己队列](/assets/slides/lec05/slide-39.jpg)

- **图示状态（步骤 2）**：在步骤 1 的红箭头上方新增一条指向右侧的红色水平箭头，红字标注：**`2. Idle thread moves work from busy thread's queue to its own queue`**（空闲线程将工作从忙碌线程的队列迁移到自己的队列）。
- 此时，`Thread 0 work queue` 中的 `bar()` 已被移除，转而出现在 `Thread 1 work queue` 的底部槽位中；`Thread 0` 依然不受干扰地继续 `Executing foo()...`。

---

### Slide 40 · 空闲线程从忙碌线程“窃取”工作（第 3 步：恢复执行）

![Slide 40：工作窃取第 3 步——Thread 1 弹出 bar() 并与 Thread 0 并行执行](/assets/slides/lec05/slide-40.jpg)

- **图示状态（步骤 3）**：`Thread 1` 从自己的队列中弹出 `bar()` 并恢复其执行，底部显示 **`Executing bar()...`**，红字标注：**`3. Thread resumes execution`**（线程恢复执行）。
- 至此，`Thread 0` 正在运行 `foo()`，而 `Thread 1` 正在并行运行 `bar()`，两个工作队列均已清空，双核实现了真正的并行计算。

---

### Slide 41 · 核心设计抉择：派生时先跑子任务还是先跑延续？

![Slide 41：子任务窃取（child stealing）与延续窃取（continuation stealing）策略对比](/assets/slides/lec05/slide-41.jpg)

回到同一个 `cilk_spawn foo(); bar(); cilk_sync;` 场景（上方红框再次标明 `foo()` 为 `spawned child`，`bar(); cilk_sync;` 为 `continuation`），调度器面临一个根本性的设计分支：

1. **先运行延续，把子任务入队稍后执行**（*Run continuation first: queue child for later execution*）
   - 被暴露给其他线程窃取的是**子任务**，称为**子任务窃取**（“child stealing”）。
2. **先运行子任务，把延续入队稍后执行**（*Run child first: enqueue continuation for later execution*）
   - 被暴露给其他线程窃取的是**延续**，称为**延续窃取**（“continuation stealing”）。

- **关键追问**：我们究竟应该选择哪一种实现方案？（*Which implementation do we choose?*）接下来三页将通过循环派生案例给出决定性答案。

---

### Slide 42 · 策略对比（一）：先运行延续（子任务窃取）的 $O(N)$ 空间爆炸

![Slide 42：先运行延续（child stealing）在循环派生下的广度优先展开与 O(N) 队列膨胀](/assets/slides/lec05/slide-42.jpg)

考察一个线程执行如下循环派生代码（右上角图示为依次分叉出 `foo(0), foo(1), foo(2), foo(3), ..., foo(N-1)` 的扁平扇出图）：

```cpp
for (int i=0; i<N; i++) {
    cilk_spawn foo(i);
}
cilk_sync;
```

- **先运行延续（“child stealing”）的表现**：
  - 调用线程在真正执行任何一次 `foo(i)` 之前，会先把**所有 $N$ 次迭代**对应的子任务全部派生并塞入队列！
  - **心智模型**：相当于对调用图进行**广度优先遍历**（breadth-first traversal），需要消耗高达 **$O(N)$ 的队列存储空间**（最坏情况下的最大空间开销）；
  - **执行序与局部性问题**：即便根本没有其他线程来窃取，该线程的执行顺序也与删去 `cilk_spawn` 后的串行程序截然不同（缓存局部性被破坏）。
- **右侧队列图示**：`Thread 0 work queue` 从顶到底被密密麻麻塞满了 `foo(0)`, `...`, `foo(N-2)`, `foo(N-1)`，而 `Thread 0` 至今一个 `foo()` 都还没开始跑！

---

### Slide 43 · 策略对比（二）：先运行子任务（延续窃取）的深度优先优势

![Slide 43：先运行子任务（continuation stealing）在循环派生下仅入队单个延续且保持串行执行序](/assets/slides/lec05/slide-43.jpg)

面对完全相同的 `for (int i=0; i<N; i++) cilk_spawn foo(i); cilk_sync;` 循环：

- **先运行子任务（“continuation stealing”）的表现**：
  - 调用线程仅仅在队列中创建**一个**可供窃取的条目——即代表“剩余所有迭代”的那一个延续（图示队列中仅有单条红字条目 **`cont: i=1`**）；
  - 如果没有发生窃取，线程完成 `foo(0)` 后会不断从自己的工作队列弹出延续，推进 `i` 并压入更新后的新延续，如此循环往复；
  - **执行序一致性**：在无窃取的情况下，程序的执行顺序与把 `cilk_spawn` 全部移除后的纯串行程序**完全一致**；
  - **心智模型**：相当于对调用图进行**深度优先遍历**（depth-first traversal），拥有极佳的栈空间利用率与缓存局部性。
- **右侧状态图示**：`Thread 0` 立即开始 `Executing foo(0)...`，其工作队列里只占用了 1 个槽位（`cont: i=1`）。

---

### Slide 44 · 延续窃取的并发演进与严格空间上界定理

![Slide 44：延续被 Thread 1 窃取后的推进过程与 T 倍栈空间上界定理](/assets/slides/lec05/slide-44.jpg)

继续跟踪 Slide 43 的循环派生，观察发生窃取后的演化过程：

- **先运行子任务（“continuation stealing”）的窃取流程**：
  - `Thread 0` 压入循环变量 `i` 推进 1 后的延续（`cont: i=1`）；
  - 当该延续被空闲的 `Thread 1` 窃取后，窃取者 `Thread 1` 会立即接管循环：为下一个迭代 `i=1` 派生并直接执行 `foo(1)`，同时把推进后的新延续 **`cont: I=2`**（保留原图大小写）压入 `Thread 1` 自己的工作队列；
  - **经典理论保证（Cilk 空间界定理）**：可以严格证明，对于拥有 $T$ 个工作线程的系统，采用延续窃取时，整个系统消耗的工作队列与栈总存储空间**绝不会超过单线程串行执行所需栈空间的 $T$ 倍**：

$$S_T \le T \cdot S_1$$

- **右侧状态图示**：`Thread 0` 正运行 `Executing foo(0)...`（队列已空），`Thread 1` 正并行运行 `Executing foo(1)...`（队列底部存有 `cont: I=2`）。

---

### Slide 45 · 快速排序的工作窃取实例（200 个元素）

![Slide 45：200 元素并行快排中 Thread 0 工作队列的延续分层与窃取端选择问题](/assets/slides/lec05/slide-45.jpg)

以包含 **200 个元素**的并行快速排序为例，深入观察工作队列中的内容分布：

- **左上角代码**：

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

- **底部队列状态**（假设 `Thread 0` 按“先跑子任务”规则连续向下递归划分了三次）：
  - 第一次划分 `[0, 200]`：把右半区延续 **`cont: 101-200`** 压入队列，转去处理 `[0, 100]`；
  - 第二次划分 `[0, 100]`：把右半区延续 **`cont: 51-100`** 压入队列，转去处理 `[0, 50]`；
  - 第三次划分 `[0, 50]`：把右半区延续 **`cont: 26-50`** 压入队列，当前 `Thread 0` 正在 **`Working on 0-25...`**；
  - 于是 `Thread 0 work queue` 中从上（顶部）到下（底部）依次排列着：`cont: 101-200`（100 个元素）、`cont: 51-100`（50 个元素）、`cont: 26-50`（25 个元素），而 `Thread 1`、`Thread 2` 的队列均为空。
- **核心设计问题**：其他空闲线程应当窃取队列中的哪一份工作？（例如，**从顶部偷，还是从底部偷**？）
  - *What work in the queue should other threads steal? (e.g., steal from top or bottom)*

---

### Slide 46 · 实现工作窃取（第 1 步）：每线程双端队列（Deque）

![Slide 46：双端队列规则——本地线程操作底部，远程线程从顶部窃取大块延续](/assets/slides/lec05/slide-46.jpg)

- **数据结构选择**：每个工作线程的工作队列都实现为一个**双端队列**（dequeue / double ended queue）：
  - **本地线程**（Local thread）：从队列的**尾部**（底端，tail / bottom）执行压入（push）和弹出（pop），行为类似 LIFO 栈；
  - **远程线程**（Remote threads）：从队列的**头部**（顶端，head / top）执行窃取（steal）。
- **图示过程**：
  - 空闲的 `Thread 1` 发起 `Steal!`，从 `Thread 0` 双端队列的最顶部偷走了工作量最大的 **`cont: 101-200`** 放入自己队列；
  - 空闲的 `Thread 2` 紧接着发起 `Steal!`，从 `Thread 0` 双端队列的新顶部偷走了次大的 **`cont: 51-100`** 放入自己队列；
  - `Thread 0` 自己的队列底端依然保留着离它当前数据 `[0, 25]` 最近的 **`cont: 26-50`**，同时继续 `Working on 0-25...`。

---

### Slide 47 · 实现工作窃取（第 2 步）：各线程在独立大区间并行拆分

![Slide 47：Thread 1 和 Thread 2 窃取大块区间后各自展开独立划分](/assets/slides/lec05/slide-47.jpg)

在双端队列规则（本地线程操作 bottom、远程线程窃取 top）下，三个线程各自并行推进：

- **`Thread 0`**：继续 `Working on 0-25...`，队列存有 `cont: 26-50`；
- **`Thread 1`**：对其偷来的 `[101, 200]` 执行划分后，将右半区 **`cont: 151-200`** 压入自己队列底端，自己开始 `Working on 101-150...`；
- **`Thread 2`**：对其偷来的 `[51, 100]` 执行划分后，将右半区 **`cont: 76-100`** 压入自己队列底端，自己开始 `Working on 51-75...`。

可以看到，一次成功的顶部窃取，让每个窃取线程瞬间获得了一大片互不重叠的连续内存区间！

---

### Slide 48 · 实现工作窃取（第 3 步）：局部深化递归并持续生产可窃取工作

![Slide 48：三个线程继续向下递归划分，各自本地队列不断积累邻近延续](/assets/slides/lec05/slide-48.jpg)

三个线程继续沿各自负责的子数组深度优先递归，完全无需跨核通信：

- **`Thread 0`**：进一步拆分 `[0, 25]`，队列自上而下为 `cont: 26-50`、`cont: 13-25`，正在 `Working on 0-12...`；
- **`Thread 1`**：连续拆分 `[101, 150]` 和 `[101, 125]`，队列自上而下为 `cont: 151-200`、`cont: 126-150`、`cont: 114-125`，正在 `Working on 101-113...`；
- **`Thread 2`**：进一步拆分 `[51, 75]`，队列自上而下为 `cont: 76-100`、`cont: 64-75`，正在 `Working on 51-63...`。

---

### Slide 49 · 实现工作窃取：受害者选择策略与顶部窃取的三大优势

![Slide 49：随机选择窃取目标与从双端队列顶部窃取的三大工程优势](/assets/slides/lec05/slide-49.jpg)

- **受害者选择策略**（Choice of victim）：空闲线程**随机挑选**（randomly choose）另一个工作线程尝试窃取其工作（无需维护全局最忙线程表，避免中心化瓶颈，且理论证明期望窃取次数极低）。
- **从双端队列顶部（top）窃取的三大决定性优势**：
  1. **窃取最大块的工作**（Steals largest amount of work）：显著**减少全局窃取总次数**，摊薄窃取与通信开销；
  2. **最大化每个线程的数据局部性**（Maximum locality）：与“先运行子任务”策略结合时，本地线程总是先从队列底端弹出刚刚处理完数据的紧邻区间（仍热留在 L1/L2 缓存中），而远程线程偷走的则是内存地址最远、尚未加载进当前核缓存的大块区域；
  3. **最小化双端队列争用**（No contention on same elements）：窃取线程操作队头（top），本地线程操作队尾（bottom），两者几乎不会争抢同一个队列元素（仅当队列只剩最后一个元素时才需要同步）——这使得高效的**无锁双端队列**（lock-free dequeue，如 Chase-Lev deque）成为可能。

---

### Slide 50 · 先子任务工作窃取对分治并行结构的天然偏好

![Slide 50：线性 for 循环派生与递归二分分治派生（recursive_for）的并行展开速度对比](/assets/slides/lec05/slide-50.jpg)

**核心洞见**：采用“先跑子任务”的工作窃取调度器天然期待**分治式并行**（*Child-first work stealing scheduler anticipates divide-and-conquer parallelism*）。

- **左侧写法（扁平 `for` 循环逐一派生）**：

```cpp
for (int i=0; i<N; i++) {
    cilk_spawn foo(i);
}
cilk_sync;
```

- **右侧写法（二分递归 `recursive_for` 分治派生）**：

```cpp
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

> 注：原幻灯片右侧代码中的中点计算简写为了 `int mid = (end - start) / 2;`（在 `start != 0` 的右半区间会出错），实际工程实现应写为 `int mid = start + (end - start) / 2;`。

- **底部执行图对比与结论**：
  - **左图**：单一主干串行地逐个吐出 `foo(0), foo(1), foo(2), foo(3), ..., foo(N-1)`，每次窃取只能接手主循环再往前剥离 1 个元素，工作生成本身是线性的；
  - **右图**：主干先将 `(0, N/2)` 交给子分支，自己处理 `(N/2, N)` 再派生 `(N/2, 3N/4)`；而 `(0, N/2)` 被窃取后又能同时内部派生 `(0, N/4)` 和 `(N/4, 3N/8)`，`(N/2, 3N/4)` 则同时派生 `(N/2, 5N/8)`。
  - **核心结论**：**右侧代码能够并行地生成工作（而左侧代码不能），因此它能以对数级深度 $O(\log P)$ 迅速填满整台并行机器的所有核心**（这正是 Cilk Plus 内置 `cilk_for` 编译器自动做的底层变换！）。

---

## 六、`cilk_sync` 同步机制的实现与贪心连接调度（Slides 51–63）

### Slide 51 · 实现 `cilk_sync`：循环临近结束时的多核状态

![Slide 51：cilk_sync 同步问题场景——四个线程分别执行循环末尾的 foo(6) 至 foo(9)](/assets/slides/lec05/slide-51.jpg)

现在考察运行时系统如何高效实现同步屏障 `cilk_sync`。考虑以下代码（右上角图示 `foo(0)` 至 `foo(9)` 全部汇入 `cilk_sync`，完成后执行 `bar()`）：

```cpp
for (int i=0; i<10; i++) {
    cilk_spawn foo(i);
}
cilk_sync;
bar();
```

- **底部线程状态快照**（红字标注：循环中所有工作即将完成时的各工作线程状态，*State of worker threads when all work from loop is nearly complete*）：
  - `Thread 0`：正在 `Working on foo(9)...`，其队列底部存有循环结束后的延续 **`cont: i=10`**（即即将执行 `cilk_sync; bar();`）；
  - `Thread 1`：正在 `Working on foo(7)...`（队列为空）；
  - `Thread 2`：正在 `Working on foo(8)...`（队列为空）；
  - `Thread 3`：正在 `Working on foo(6)...`（队列为空）。
- **核心问题**：如果 `Thread 0` 率先跑完 `foo(9)` 并弹出 `cont: i=10`，但 `Thread 1/2/3` 还没跑完 `foo(6)/foo(7)/foo(8)`，`Thread 0` 绝不能贸然运行 `bar()`；反过来，当最后一个 `foo` 终于完成时，系统怎么知道现在可以安全执行 `bar()` 了？

---

### Slide 52 · 实现同步情形一：未发生窃取（No-op 零开销路径）

![Slide 52：同步实现情形一——若无任何窃取发生，cilk_sync 退化为空操作（no-op）](/assets/slides/lec05/slide-52.jpg)

- **同步块标识**（左上角红色竖线括住整个循环与 `cilk_sync`）：编译器为每个包含 `cilk_spawn` 与对应 `cilk_sync` 的作用域分配一个块编号 **`block (id: A)`**，并在 `cilk_sync` 旁标注：**同步在 block A 内派生的所有调用**（`Sync for all calls spawned within block A`）。
- **无窃取情形的状态**：
  - 整个循环从 `i=0` 到 `i=9` 全部由 `Thread 0` 独自串行完成，从未被其他线程窃取过；
  - 此时 `Thread 0` 正在 `Working on foo(9), id=A...`，队列中存有 `cont: i=10 (id=A)`，`Thread 1` 队列为空。
- **核心优化（零开销路径）**：**如果没有任何工作被其他线程窃取，那么在到达同步点时根本不需要做任何同步操作——`cilk_sync` 直接就是一个空操作（no-op）！**（*If no work has been stolen by other threads, then there's nothing to do at the sync point. `cilk_sync` is a no-op.*）

---

### Slide 53 · 实现同步情形二（第 1 步）：开始执行 `foo(0)` 并入队延续

![Slide 53：同步实现情形二第 1 步——Thread 0 执行 foo(0) 并入队 cont: i=0 (id=A)](/assets/slides/lec05/slide-53.jpg)

下面分 9 步完整演示**发生窃取**时 `cilk_sync` 的运行时状态机演进（始终围绕同一段 `block (id: A)` 代码及其 Fork-Join 图）：

- **第 1 步初始状态**：
  - `Thread 0` 进入循环第 0 次迭代，遇到 `cilk_spawn foo(0)`；
  - 它将带有同步块标识的延续 **`cont: i=0 (id=A)`** 压入 `Thread 0 work queue`，然后自己立即开始 **`Working on foo(0), id=A...`**；
  - 此时尚未发生窃取，运行时**还没有**为 `block A` 分配任何同步描述符，`Thread 1` 队列为空。

---

### Slide 54 · 实现同步情形二（第 2 步）：首次窃取与按需创建块描述符

![Slide 54：同步实现情形二第 2 步——Thread 1 窃取延续并触发创建 block A 描述符（spawn: 1, done: 0）](/assets/slides/lec05/slide-54.jpg)

- **触发窃取**：空闲的 `Thread 1` 发起 `Steal!`，从忙碌的 `Thread 0` 队列中偷走了 `cont: i=0, id=A` 放入自己的工作队列；
- **留下窃取标记**：`Thread 0 work queue` 的原槽位被写入 **`STOLEN (id=A)`** 标记，用于在 `Thread 0` 完成 `foo(0)` 返回时通知它“你的延续已经被偷走了”；
- **按需创建描述符（Descriptor）**：仅在此时，运行时才为 `block A` 创建一个共享**描述符**（图示最左侧灰色小框：`id=A | spawn: 1, done: 0`）：
  - 描述符追踪两项计数：该同步块内尚未结清的派生总数（`spawn`）以及已完成的数量（`done`）；
  - 此处 `spawn: 1` 对应的正是 `Thread 0` 正在运行的 `foo(0)`——因为延续的所有权在窃取后已经转移到了 `Thread 1` 手中。

---

### Slide 55 · 实现同步情形二（第 3 步）：窃取者继续派生并递增 `spawn` 计数

![Slide 55：同步实现情形二第 3 步——Thread 1 运行 foo(1) 并入队 cont: i=1，描述符更新为 spawn: 2, done: 0](/assets/slides/lec05/slide-55.jpg)

- 接管延续的 `Thread 1` 推进循环至 `i=1`：将新延续 **`cont: i=1, id=A`** 压入 `Thread 1 work queue`，自己开始 **`Working on foo(1), id=A...`**；
- 同时通过红色弯箭头 **`Update count`** 更新 `block A` 的描述符，使其 `spawn` 计数递增为 2：**`id=A | spawn: 2, done: 0`**（对应正在并行运行的 `foo(0)` 和 `foo(1)`）。

---

### Slide 56 · 实现同步情形二（第 4 步）：二次窃取（`Thread 2` 加入并行）

![Slide 56：同步实现情形二第 4 步——Thread 2 从 Thread 1 窃取延续并运行 foo(2)，描述符更新为 spawn: 3, done: 0](/assets/slides/lec05/slide-56.jpg)

- 空闲的 `Thread 2` 发起 `Steal!`，从 `Thread 1 work queue` 中偷走了 `cont: i=1, id=A`（并在 `Thread 1` 队列中留下 **`STOLEN (id=A)`** 标记）；
- `Thread 2` 恢复延续，将新延续 **`cont: i=2, id=A`** 压入自己的工作队列，并开始 **`Working on foo(2), id=A...`**；
- 描述符的 `spawn` 计数随之更新为 3：**`id=A | spawn: 3, done: 0`**；此时三个线程分别并行执行 `foo(0)`、`foo(1)`、`foo(2)`。

---

### Slide 57 · 实现同步情形二（第 5 步）：完成任务递增 `done` 且绝不阻塞

![Slide 57：同步实现情形二第 5 步——Thread 0 完成 foo(0) 更新 done 为 1 并立刻进入 Idle 状态](/assets/slides/lec05/slide-57.jpg)

- **`Thread 0` 率先完成 `foo(0)`**（*Thread 0 completes `foo(0)`*）！
- `Thread 0` 回到自己的队列准备弹出延续时，看到了 **`STOLEN (id=A)`** 标记；
- 于是它原子更新 `block A` 的描述符，将 `done` 计数加 1，描述符变为 **`id=A | spawn: 3, done: 1`**；
- **关键行为**：由于 `done < spawn`（仍有派生未完成），`Thread 0` **绝不阻塞干等**，而是立即变为 **`Idle!`** 状态，准备立刻去窃取系统中的其他工作。

---

### Slide 58 · 实现同步情形二（第 6 步）：空闲的 `Thread 0` 反向窃取延续

![Slide 58：同步实现情形二第 6 步——Thread 0 反向窃取更多工作运行 foo(3)，描述符更新为 spawn: 4, done: 1](/assets/slides/lec05/slide-58.jpg)

- 进入空闲的 `Thread 0` 立刻去窃取新工作（*Thread 0 steals more work*）：它从 `Thread 2` 的工作队列中偷走了 `cont: i=2, id=A`，并在 `Thread 2` 队列原位置留下 **`STOLEN (id=A)`** 标记；
- `Thread 0` 推进循环至 `i=3`，将新延续 **`cont: I=3, id=A`**（保留原图大小写）压入自己队列，并开始 **`Working on foo(3), id=A...`**；
- 描述符随之更新为 **`id=A | spawn: 4, done: 1`**，三个线程继续满载并行。

---

### Slide 59 · 实现同步情形二（第 7 步）：计算临近收尾（`spawn: 10, done: 9`）

![Slide 59：同步实现情形二第 7 步——仅剩 Thread 2 正在完成最后一个任务 foo(9)](/assets/slides/lec05/slide-59.jpg)

- 经过多轮协作执行，整个循环的计算临近尾声（*Computation nearing end... Only `foo(9)` remains to be completed.*）：
  - `Thread 0` 与 `Thread 1` 均已完成各自手头的任务并处于 **`Idle!`** 状态（两者队列中仍显示 `STOLEN (id=A)`）；
  - `Thread 2` 正在执行最后一次迭代 **`Working on foo(9), id=A...`**，其工作队列中保存着循环结束后的最终延续 **`cont: i=10, id=A`**；
  - 描述符计数为 **`id=A | spawn: 10, done: 9`**。

---

### Slide 60 · 实现同步情形二（第 8 步）：最后一个派生完成（`done == spawn`）

![Slide 60：同步实现情形二第 8 步——Thread 2 完成 foo(9)，描述符达成 spawn: 10, done: 10](/assets/slides/lec05/slide-60.jpg)

- **最后一个派生任务完成**（*Last spawn completes.*）：`Thread 2` 跑完 `foo(9)`，更新描述符的 `done` 计数至 10，使描述符达到 **`id=A | spawn: 10, done: 10`**（满足同步条件 `done == spawn`）。
- 此时三个线程的瞬时状态均显示 `Idle!`，而 `Thread 2` 的工作队列底部正躺着已经就绪的最终延续 **`cont: i=10, id=A`**。

---

### Slide 61 · 实现同步情形二（第 9 步）：接管延续执行 `bar()` 并释放描述符

![Slide 61：同步实现情形二第 9 步——Thread 2 恢复延续开始运行 bar()，block A 描述符释放](/assets/slides/lec05/slide-61.jpg)

- 满足同步条件后，**`Thread 2` 立刻恢复延续并开始执行 `bar()`**（底部状态变为 **`Working on bar()...`**）；
- 与此同时，**`block A` 的描述符随之释放回收**（*Note block A descriptor is now free.*），图示左侧的描述符方框消失，三个工作队列全部清空，`Thread 0` 和 `Thread 1` 保持 `Idle!`（若系统别处还有任务则会立刻继续窃取）。
- **极其耐人寻味的细节**：最初进入循环并启动 `foo(0)` 的是 **`Thread 0`**，但跨越 `cilk_sync` 后真正继续执行 `bar()` 的却是完成最后一个任务的 **`Thread 2`**！

---

### Slide 62 · Cilk 的贪心连接调度策略与低开销本质

![Slide 62：Cilk 的贪心连接调度策略（Greedy Join Scheduling）与低开销核心原则](/assets/slides/lec05/slide-62.jpg)

- **贪心连接调度策略**（Greedy join scheduling policy）：
  - 所有线程只要手头无事可做，就会始终积极尝试窃取工作；
  - 只有当整个系统中确实再无任何工作可窃取时，线程才会进入空闲状态；
  - 最初发起 `cilk_spawn` 的工作线程，**未必**就是最终执行 `cilk_sync` 之后逻辑的那个工作线程。
- **切记 Cilk 高效运行的底层根源**：
  - 记录窃取状态（bookkeeping steals）以及创建/维护同步描述符的额外开销，**仅仅在真正发生窃取时才会产生**；
  - 如果每次窃取的都是大块工作（得益于从双端队列顶部窃取），窃取事件在整个程序运行期间应当**极少发生**；
  - 在绝大多数时间里，每个工作线程都只是在自己私有的本地双端队列底端执行极轻量的本地 `push` 与 `pop` 操作，性能几乎媲美原生函数调用栈。

---

### Slide 63 · Cilk 全讲总结

![Slide 63：Cilk 与 Fork-Join 调度全讲核心总结](/assets/slides/lec05/slide-63.jpg)

- **Fork-Join 并行**是表达分治（divide-and-conquer）算法的自然范式：
  - 本讲以 **Cilk Plus** 作为具体示例，但许多其他现代并行编程系统（例如 OpenMP）也同样提供了类似的 fork/join 原语。
- **Cilk Plus 运行时**借助一个**局部性感知的工作窃取调度器**（locality-aware work stealing scheduler）高效实现了 `spawn / sync` 抽象：
  - **始终先运行被派生的子任务**（即**延续窃取 / continuation stealing**），保证工作空间严格有界、深度优先执行且缓存局部性最优；
  - **在 join 同步点采取贪心调度行为**（*Greedy behavior at join*）：线程绝不在 join 处阻塞空等，而是立即去寻找并窃取系统中的其他可用工作。
