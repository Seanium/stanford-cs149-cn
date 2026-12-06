本讲为 Stanford CS149（Parallel Computing，2025 年秋季学期）的开篇课程，由 **Kayvon Fatahalian 教授**与 **Kunle Olukotun 教授**联合讲授，完整逐页对应官方幻灯片共 86 页。课程围绕两个贯穿全学期的核心追问展开：**为什么现代计算必须走向并行**（Why Parallelism），以及**为什么光有并行远远不够，还必须追求极致效率**（Why Efficiency）？全讲依次覆盖并行计算机定义与三大课堂现场实验、课程三大主线与考核安排、处理器指令执行模型与超标量指令级并行（ILP）的边际收益递减、摩尔定律与 CMOS 功耗墙（Power Wall）、多核与异构硬件生态、能耗驱动的领域专用加速器，以及以内存地址空间抽象、访存停顿、多级缓存局部性与数据搬运能耗为核心的高效计算底层规律。

---

## 1. 课程导论：并行计算机定义与三大课堂实验

### Slide 01 · 课程封面：为什么需要并行？为什么需要效率？

![Slide 01：课程封面——为什么需要并行？为什么需要效率？](/assets/slides/lec01/slide-01.jpg)

- **课程名称**：Parallel Computing（并行计算）——Stanford CS149，2025 年秋季学期（Fall 2025）。
- **第 1 讲（Lecture 1）主题**：**为什么需要并行（Why Parallelism?）**与**为什么需要效率（Why Efficiency?）**。

---

### Slide 02 · 授课教师欢迎页

![Slide 02：主讲教师欢迎页——Kayvon 教授与 Olukotun 教授](/assets/slides/lec01/slide-02.jpg)

- **欢迎来到 CS149（Hello!）**
- 本课程由两位教授共同主讲，页面展示了两位授课教师的肖像：
  - **Prof. Kayvon**（Kayvon Fatahalian 教授）
  - **Prof. Olukotun**（Kunle Olukotun 教授）

---

### Slide 03 · 并行计算机的通用定义

![Slide 03：并行计算机的通用定义以及对性能与效率的双重关注](/assets/slides/lec01/slide-03.jpg)

- **一个通用定义**（One common definition）：
  > **并行计算机是一组协同工作以快速求解问题的处理单元集合**（A parallel computer is a collection of processing elements that cooperate to solve problems quickly）。
- 定义背后的两层核心诉求（图中分别以箭头标注在“协同快速求解”和“处理单元集合”之上）：
  - **我们关注性能，并且关注效率**（We care about performance, and we care about efficiency）——对应“快速求解问题”；
  - **我们将利用多个处理单元来达成这一目标**（We're going to use multiple processing elements to get it）——对应“处理单元的集合”。

---

### Slide 04 · 课堂实验 1（DEMO 1）：我们的第一个并行程序

![Slide 04：课堂实验 1——我们的第一个并行程序](/assets/slides/lec01/slide-04.jpg)

- **DEMO 1**：**我们的第一个并行程序**（our first parallel program）。
- 在写下任何一行代码之前，教授首先通过教室内的现场互动实验，让两位同学分别扮演“处理器”，协作完成一项计数/求和任务，带领全班直观体验并行执行与串行执行的差异。

---

### Slide 05 · 加速比（Speedup）的数学定义

![Slide 05：加速比（Speedup）的数学定义](/assets/slides/lec01/slide-05.jpg)

使用并行处理（Parallel Processing）的一个最核心动机，就是获得**加速比**（Speedup）。针对某个给定问题，使用 $P$ 个处理器所能取得的加速比定义为：

$$
\text{speedup}(\text{using } P \text{ processors}) = \frac{\text{execution time (using } 1 \text{ processor)}}{\text{execution time (using } P \text{ processors)}}
$$

即：**单处理器执行时间**与**使用 $P$ 个处理器协同执行时间**的比值。

---

### Slide 06 · 实验 1 的课堂观察：通信限制加速比

![Slide 06：实验 1 的课堂观察——通信开销限制最大加速比](/assets/slides/lec01/slide-06.jpg)

- **实验 1 的课堂观察**（Class observations from demo 1）：
  - **通信限制了所能达到的最大加速比**（Communication limited the maximum speedup achieved）：
    - 在本实验中，“通信”表现为参与协作的同学彼此传递各自算出的**部分和**（partial sums）。
  - **降低通信开销有效提升了加速比**（Minimizing the cost of communication improved speedup）：
    - 课堂中通过让扮演“处理器”的同学在物理位置上靠得更近（或者允许他们直接大声喊出结果），显著降低了通信延迟，进而改善了整体加速比。

---

### Slide 07 · 课堂实验 2（DEMO 2）：扩展至四个“处理器”

![Slide 07：课堂实验 2——扩展至四个处理器](/assets/slides/lec01/slide-07.jpg)

- **DEMO 2**：**扩展至四个“处理器”**（scaling up to four "processors"）。
- 实验将并行规模扩大到 4 名学生同时协作，用以观察当处理单元数量翻倍后出现的新一类并行瓶颈。

---

### Slide 08 · 实验 2 的课堂观察：负载不均衡

![Slide 08：实验 2 的课堂观察——任务分配不均限制加速比](/assets/slides/lec01/slide-08.jpg)

- **实验 2 的课堂观察**（Class observations from demo 2）：
  - **工作分配不均限制了加速比**（Imbalance in work assignment limited speedup）：
    - 部分扮演“处理器”的同学提前做完了分配到的任务并陷入**空闲**（idle）状态，而其他同学仍在继续处理各自繁重的工作量。
  - **改进工作分配提升了加速比**（Improving the distribution of work improved speedup）：
    - 更合理、更均衡地切分与调度任务（负载均衡，Load Balancing），能够减少处理器的空闲等待时间，从而提高整体加速比。

---

### Slide 09 · 课堂实验 3（DEMO 3）：大规模并行执行

![Slide 09：课堂实验 3——大规模并行执行](/assets/slides/lec01/slide-09.jpg)

- **DEMO 3**：**大规模并行执行**（massively parallel execution）。
- 进一步把并行规模扩大到全班同学共同参与，用来检验当“处理器”数量极大增加时，并行计算会遭遇怎样的极限约束。

---

### Slide 10 · 实验 3 的课堂观察：通信开销主导执行

![Slide 10：实验 3 的课堂观察——通信开销主导并行计算](/assets/slides/lec01/slide-10.jpg)

- **实验 3 的课堂观察**（Class observations from demo 3）：
  - 刚刚布置给全班的问题中，**通信量相对于计算量占比极高**（a significant amount of communication compared to computation）。
  - **通信开销可能会完全主导一次并行计算，从而严重限制加速比**（Communication costs can dominate a parallel computation, severely limiting speedup）。

---

## 2. 课程三大主线与学期安排

### Slide 11 · 课程主线 1：设计与编写可扩展的并行程序

![Slide 11：课程主线 1——设计与编写可扩展的并行程序](/assets/slides/lec01/slide-11.jpg)

- **课程主线 1**（Course theme 1）：**设计与编写能够良好扩展的并行程序**（Designing and writing parallel programs ... that scale!）
- **并行思维**（Parallel thinking）的三个核心步骤：
  1. **任务分解**：将工作拆分为可以安全并行执行的独立片段（Decomposing work into pieces that can safely be performed in parallel）；
  2. **任务分配**：将拆分后的工作合理指派给各个处理器（Assigning work to processors）；
  3. **通信与同步管理**：协调处理器之间的通信与同步，使其不致成为加速比的瓶颈（Managing communication/synchronization between the processors so that it does not limit speedup）。
- **完成上述任务的抽象与机制**（Abstractions/mechanisms）：
  - 使用主流并行编程语言编写实际代码（Writing code in popular parallel programming languages）。

---

### Slide 12 · 课程主线 2：并行计算机硬件实现

![Slide 12：课程主线 2——并行计算机硬件如何工作](/assets/slides/lec01/slide-12.jpg)

- **课程主线 2**（Course theme 2）：**并行计算机的硬件实现——并行计算机是如何工作的**（Parallel computer hardware implementation: how parallel computers work）。
- **高效实现并行抽象的底层机制**：
  - 各种硬件实现方案的性能特征（Performance characteristics of implementations）；
  - 设计权衡（Design trade-offs）：**性能 vs. 编程便利性 vs. 硬件成本**（performance vs. convenience vs. cost）。
- **为什么程序员必须懂硬件？**（Why do I need to know about hardware?）
  - 因为底层机器的特性确实至关重要（回想前面课堂实验中的通信速度与延迟瓶颈）；
  - 因为你在乎性能与效率——毕竟你编写并行程序的初衷就是追求极致性能！

---

### Slide 13 · 课程主线 3：深入思考效率

![Slide 13：课程主线 3——深入思考效率（快不等于高效）](/assets/slides/lec01/slide-13.jpg)

- **课程主线 3**（Course theme 3）：**思考效率**（Thinking about efficiency）。
- **核心警示**：**快 ≠ 高效**（`FAST != EFFICIENT`）。
- 仅仅因为程序在并行计算机上跑得更快了，并不代表它高效利用了硬件资源：
  - 思考：在一台拥有 10 个处理器的机器上只拿到 **2 倍加速比**（2x speedup），这算好成绩吗？（硬件利用率仅 20%！）
- **效率的两个互补视角**：
  - **程序员视角**（Programmer's perspective）：充分压榨机器已提供的硬件能力；
  - **硬件架构师视角**（HW designer's perspective）：决定在系统中集成哪些最值得投入的能力，最大化**性能成本比**（performance/cost），这里的“成本”可以是芯片硅片面积（silicon area）、功耗（power）等关键物理预算。

---

### Slide 14 · 章节过渡：课程事务与安排

![Slide 14：章节过渡——课程事务与安排（Course logistics）](/assets/slides/lec01/slide-14.jpg)

- **课程事务与安排**（Course logistics）：接下来介绍课程主页、参考资料、编程作业、迟交政策、书面作业、随堂参与度及总评成绩构成。

---

### Slide 15 · 课程入门：主页与参考书说明

![Slide 15：课程入门——课程主页与无指定教材说明](/assets/slides/lec01/slide-15.jpg)

- **课程官网**（The course web site）：https://cs149.stanford.edu
- **教材**（Textbook）：
  - 本课程**不设统一教材**（如今互联网上的优质参考资料已经非常丰富），同时可在课程官网查看推荐的参考书目与阅读材料。
- **右侧官网页面截图信息**：
  - 上课时间：每周二、周四（Tues/Thurs）10:30–11:50 am；地点：NVIDIA Auditorium；授课教师：Kayvon Fatahalian 与 Kunle Olukotun。
  - 页面同时展示了 2025 年秋季前八讲的日程预览（9 月 23 日至 10 月 16 日），依次覆盖：为什么并行与高效、现代多核处理器（上/下）与 ISPC 编程抽象、并行化思维实战、任务分发与调度优化、局部性与通信优化、GPU 架构与 CUDA 编程、数据并行思维。

---

### Slide 16 · 五项编程作业与搭档政策

![Slide 16：五项编程作业概览与组队搭档配对说明](/assets/slides/lec01/slide-16.jpg)

本学期共有**五项编程作业**（Five programming assignments），页面配图直观展示了各自对应的硬件与算法模型：

1. **Assignment 1**：在多核 CPU 上进行 ISPC 编程（ISPC programming on multi-core CPUs）——配图为 Intel Xeon 处理器；
2. **Assignment 2**：调度任务图（scheduling a task graph）——配图为任务队列（Task Queue）、线程池（Thread Pool）与已完成任务队列（Completed Tasks）的调度架构图；
3. **Assignment 3**：在 NVIDIA GPU 上使用 CUDA 编写图形渲染器（Writing a renderer in CUDA on NVIDIA GPUs）——配图为半透明圆渲染效果与 NVIDIA GPU 显卡；
4. **Assignment 4**：在 AI 加速器上优化深度神经网络计算（Optimizing DNN Computations on an AI Accelerator）——配图为专用 AI 加速器板卡；
5. **Assignment 5**：编写世界上最快的 CUDA 内核（Write the World's Fastest CUDA Kernels）——配图为类似 FlashAttention 的 HBM 与片上 SRAM 分块计算数据流图。

- **搭档协作政策**（右侧文字）：
  - 编程作业可**自愿选择与一名搭档合作完成**（optionally be done with a partner）；
  - 课程组理解寻找搭档可能会带来压力；
  - 只需在**周五中午**（Friday noon）前填写搭档申请表（partner request form），课程组就会为你自动匹配搭档！

---

### Slide 17 · 作业迟交额度（Late Days）政策

![Slide 17：迟交额度（Late Days）政策细则](/assets/slides/lec01/slide-17.jpg)

- **本学期共有 8 天迟交额度**（eight late days for the quarter）：
  - **仅可用于编程作业 1 至 4**，**不可用于编程作业 5**（not programming assignment 5）。
- **设立迟交额度的初衷**：为同学提供充足弹性，以应对整个学期中几乎所有可能出现的常规状况：
  - 包括其他课程的课业压力、进度暂时落后、大多数常见病症、体育或课外活动、学术会议差旅等；
  - 课程组**仅在极其特殊的例外情况下**（exceptional circumstances）才会批准额外迟交天数。
- **提前申请规则**：
  - 如因可预见的特殊情况需要申请额外迟交额度，必须在**原定截止时间前至少 48 小时**提出申请；
  - 若属于本可合理提前规划的情况，迟交延期申请将被拒绝。

---

### Slide 18 · 四项书面作业（Written Assignments）

![Slide 18：书面作业形式、三人小组制与备考价值](/assets/slides/lec01/slide-18.jpg)

- **数量与评分标准**：本学期共有**四项书面作业**（four written assignments）；其中部分题目按**正确性**（correctness）评分，另一部分按**投入与思考努力程度**（effort）评分。
- **三人小组协作制**（teams of three）：
  - 由课程组**随机分配队友**（每次作业更换不同队友）；
  - 组内队友会互相评估彼此对团队的贡献（课程组会将反馈转达给你）。
- **题目来源与训练目的**：书面作业包含经过改编的往年考题，因此能够：
  - 帮助你反复操练课程核心概念；
  - 让你提前熟悉期中、期末考试的题型与风格。

---

### Slide 19 · 随堂参与度（Per-lecture Participation）

![Slide 19：随堂参与度与课后测验提交规则](/assets/slides/lec01/slide-19.jpg)

- **无强制到课考勤，但有每讲参与度要求**（no attendance requirement, but there is a per-lecture attendance/participation requirement）：
  - 目标是鼓励所有同学紧跟课程节奏，在课堂现场或课后次日内观看并积极思考每一讲的内容。
- **课堂现场答题**：
  - 每次课上，教授会在自选时机发布一道“随堂小测题”（quiz question）；
  - 到堂同学可当场作答直接获得该讲参与分。
- **缺席现场时的补交机制**：
  - 若未到现场听课，系统将提供另一份（略长一些的）小测验，必须在**该讲结束后 36 小时内**（即**次日晚 11:50 pm 前**）完成提交。

---

### Slide 20 · 课程成绩构成（Grades）

![Slide 20：课程总评成绩权重与考试时间安排](/assets/slides/lec01/slide-20.jpg)

| 考核项目 | 成绩占比 | 说明与时间安排 |
| :--- | :---: | :--- |
| **编程作业**（Programming assignments） | **56%** | 共 5 次编程作业 |
| **书面作业**（Written assignments） | **12%** | 共 4 次书面作业 |
| **每讲参与度**（Per-lecture participation） | **4%** | 本讲之后共 17 讲，参与满 15 讲即得满分 |
| **期中考试**（Midterm exam） | **12%** | 11 月 18 日晚间举行，时长 2 小时 |
| **期末考试**（Final exam） | **16%** | 按学校统一排考时段：12 月 11 日下午 3:30 pm |

---

## 3. 为什么需要并行：历史背景、处理器执行与指令级并行（ILP）

### Slide 21 · 章节过渡：为什么需要并行？

![Slide 21：章节过渡——为什么需要并行（Why parallelism?）](/assets/slides/lec01/slide-21.jpg)

- **为什么需要并行？**（Why parallelism?）
- 下面从处理器单线程性能演进的历史脉络切入，剖析为什么过去二十年软件行业彻底告别了“坐等 CPU 升级自动提速”的时代。

---

### Slide 22 · 历史背景：为什么过去人们极力避免并行编程？

![Slide 22：历史背景——1985–2003 年单线程 CPU 性能每 18 个月翻番的趋势图](/assets/slides/lec01/slide-22.jpg)

- **单线程 CPU 性能大约每 18 个月翻一番**（Single-threaded CPU performance doubling ~ every 18 months）。
- **直接推论**：投入精力将代码并行化，在当时往往**并不划算**（not worth the time）：
  - 软件开发者什么都不用改，明年换一块新 CPU，原有代码就会自动变快。太爽了（Woot!）！
- **图表解读**（图源：Olukotun and Hammond, ACM Queue 2005）：
  - 横轴为年份（Year，1985 年至 2003 年），纵轴为对数刻度的**相对 CPU 性能**（Relative CPU Performance，从 `0.10` 到 `10000.00`）；
  - 散点沿一条近似直线稳定向上攀升：从 1985 年的不足 `1.00` 一路飙升至 2003 年的超过 `1000.00`——短短 18 年间，单线程性能实现了**超过三个数量级**（1000 倍以上）的指数级暴涨。

---

### Slide 23 · 约二十年前驱动处理器提速的两大核心引擎

![Slide 23：约二十年前单核性能提升的两大主要动力——超标量 ILP 与主频提升](/assets/slides/lec01/slide-23.jpg)

直到大约 20 年前（2000 年代中期之前），处理器单核性能高速增长主要依赖以下**两大关键动力**：

1. **挖掘指令级并行——超标量执行**（Exploiting instruction-level parallelism, superscalar execution）；
2. **不断提高 CPU 时钟频率**（Increasing CPU clock frequency）。

---

### Slide 24 · 回归基础：什么是计算机程序？

![Slide 24：回归基础——什么是计算机程序？](/assets/slides/lec01/slide-24.jpg)

- **什么是计算机程序？**（What is a computer program?）
- 为了理解超标量执行与时钟频率缩放究竟是如何工作的、又为什么最终遇到瓶颈，我们先快速回顾一下处理器执行程序的最底层机制。

---

### Slide 25 · 一段简单的 C 语言程序示例

![Slide 25：一段简单的 C 语言程序示例](/assets/slides/lec01/slide-25.jpg)

下面是一段用 C 语言编写的简单程序，将 `x` 连续翻倍 10 次并打印结果（最终输出 $2^{10} = 1024$）：

```c
int main(int argc, char** argv) {
    int x = 1;
    for (int i=0; i<10; i++) {
        x = x + x;
    }
    printf("%d\n", x);
    return 0;
}
```

---

### Slide 26 · 从处理器视角看程序：它只是一串指令列表

![Slide 26：从处理器视角看程序——经编译后的 x86-64 汇编指令序列](/assets/slides/lec01/slide-26.jpg)

经过**编译**（Compile code）后，上述 C 代码被翻译为处理器可直接执行的机器指令序列（右侧以 x86-64 反汇编形式展示）：

```asm
_main:
100000f10: pushq %rbp
100000f11: movq  %rsp, %rbp
100000f14: subq  $32, %rsp
100000f18: movl  $0, -4(%rbp)
100000f1f: movl  %edi, -8(%rbp)
100000f22: movq  %rsi, -16(%rbp)
100000f26: movl  $1, -20(%rbp)
100000f2d: movl  $0, -24(%rbp)
100000f34: cmpl  $10, -24(%rbp)
100000f38: jge   23 <_main+0x45>
100000f3e: movl  -20(%rbp), %eax
100000f41: addl  -20(%rbp), %eax
100000f44: movl  %eax, -20(%rbp)
100000f47: movl  -24(%rbp), %eax
100000f4a: addl  $1, %eax
100000f4d: movl  %eax, -24(%rbp)
100000f50: jmp   -33 <_main+0x24>
100000f55: leaq  58(%rip), %rdi
100000f5c: movl  -20(%rbp), %esi
100000f5f: movb  $0, %al
100000f61: callq 14
100000f66: xorl  %esi, %esi
100000f68: movl  %eax, -28(%rbp)
100000f6b: movl  %esi, %eax
100000f6d: addq  $32, %rsp
100000f71: popq  %rbp
100000f72: retq
```

> 注：原幻灯片末行 `100000f72` 处印作 `rets`，实际对应 x86-64 返回指令 `retq`。

- **核心结论**：从处理器的视角来看，**程序只不过是一张按序排列的处理器指令清单**（A program is just a list of processor instructions!）。

---

### Slide 27 · 形象类比：程序指令就像美食菜谱的步骤

![Slide 27：形象类比——程序指令就像墨西哥烤牛排（carne asada）的菜谱步骤](/assets/slides/lec01/slide-27.jpg)

- **就像你最爱菜肴的菜谱操作步骤一样**（Kind of like the instructions in a recipe for your favorite meals）。
- 图中展示了一份令人垂涎的墨西哥烤牛排（**Mmm, carne asada**）成品照及 7 步标准烹饪步骤（Instructions）：
  1. 在大碗中混合橙汁、橄榄油、香菜、青柠汁、柠檬汁、白葡萄酒醋、孜然、盐、胡椒、墨西哥辣椒和大蒜并充分搅匀；
  2. 预留 1/3 杯腌料，其余密封冷藏；
  3. 将剩余腌料与牛排装入大号密封冷冻袋，密封冷藏腌制至少 2 小时或过夜；
  4. 将烤炉预热至高火；
  5. 从腌料中取出牛排，用厨房纸巾轻轻吸干表面水分；
  6. 将牛排放上预热好的烤架，每面再烤 6 至 8 分钟至理想熟度（侧腹牛排较瘦，三分至五分熟口感最佳）；
  7. 离火静置 10 分钟，逆纹切薄片，淋上预留的香菜腌料即可装盘享用。
- 正如厨师逐条照着菜谱步骤操作一样，处理器也在逐条执行程序中的指令。

---

### Slide 28 · 处理器究竟做什么？

![Slide 28：处理器究竟做什么——Intel Core i9、Apple Silicon 与 NVIDIA GPU 芯片图](/assets/slides/lec01/slide-28.jpg)

- **处理器究竟做什么？**（What does a processor do?）
- 页面展示了三款具有代表性的现代处理器实物：
  - 左图：**Intel Core i9 X-series** 桌面/工作站多核 CPU；
  - 中图：**Apple Silicon** 片上系统（SoC）封装芯片（集成 CPU/GPU 与统一内存封装）；
  - 右图：**NVIDIA 数据中心 GPU** 模块（SXM 形态）。
- 无论外在形态如何复杂，所有处理器最本质的工作都是执行指令。

---

### Slide 29 · 处理器执行指令的基本结构：Kayvon 教授的极简处理器

![Slide 29：Kayvon 教授的极简处理器架构图——取指/译码、ALU 执行单元与执行上下文寄存器](/assets/slides/lec01/slide-29.jpg)

- **处理器执行指令**（A processor executes instructions）。
- 图中构建了一个教学抽象模型——**Kayvon 教授的极简处理器**（Professor Kayvon's Very Simple Processor），由三大基本部件组成：
  1. **取指/译码单元**（Fetch/Decode，橙色模块）：负责**确定下一条应该执行什么指令**（Determine what instruction to run next）；
  2. **算术逻辑单元 / 执行单元**（ALU / Execution Unit，黄色模块）：负责**执行指令所描述的具体运算操作**，该操作可能会修改处理器寄存器或计算机内存中的数值（performs the operation described by an instruction, which may modify values in the processor's registers or the computer's memory）；
  3. **执行上下文与寄存器**（Execution Context / Registers，蓝灰色模块，内含 `Register 0 (R0)` 至 `Register 3 (R3)`）：用于**维护程序运行状态**，保存作为运算输入与输出的变量值（maintain program state: store value of variables used as inputs and outputs to operations）。

---

### Slide 30 · 指令执行示例（上）：两数相加的第 1–3 步

![Slide 30：两数相加指令执行步骤 1 至 3——取指、读寄存器与 ALU 求和](/assets/slides/lec01/slide-30.jpg)

以加法指令 `add R0 <- R0, R1` 为例，在极简处理器上演示一条指令的执行过程（初始寄存器状态为 `R0: 32`、`R1: 64`、`R2: 0xff681080`、`R3: 0x80486412`）：

- **第 1 步（Step 1）**：处理器从内存中取出下一条程序指令，弄清楚接下来该做什么：
  - 指令：`add R0 <- R0, R1`
  - 语义：“请将寄存器 `R0` 中的内容与寄存器 `R1` 中的内容相加，并将加法结果存入寄存器 `R0`。”
- **第 2 步（Step 2）**：从寄存器中读取操作输入值：
  - 送入执行单元的 `R0` 内容：`32`
  - 送入执行单元的 `R1` 内容：`64`
- **第 3 步（Step 3）**：执行加法运算：
  - 执行单元完成算术运算，得出结果：`96`

---

### Slide 31 · 指令执行示例（下）：第 4 步将结果写回寄存器

![Slide 31：两数相加指令执行步骤 4——将结果 96 写回寄存器 R0](/assets/slides/lec01/slide-31.jpg)

接续上一页，完成指令执行的最后一步：

- **第 4 步（Step 4）**：将运算结果 `96` **写回寄存器 `R0`**（Store result 96 back to register R0）。
- 此时左侧执行上下文（Execution Context）中的状态更新为：`R0: 96`（红色高亮，已由原来的 `32` 覆盖更新），而 `R1: 64`、`R2: 0xff681080`、`R3: 0x80486412` 保持不变。

---

### Slide 32 · 执行程序（动画初始态）：每时钟周期执行一条指令

![Slide 32：极简处理器执行程序——初始状态，每时钟周期执行一条指令](/assets/slides/lec01/slide-32.jpg)

- **执行程序**（Execute program）——**我的极简处理器：每个时钟周期执行一条指令**（My very simple processor: executes one instruction per clock）。
- 左侧为极简处理器框图（Fetch/Decode、Execution Unit (ALU)、Execution Context），右侧为待执行的程序指令序列（尚未开始逐条推进）：

```asm
ld   r0, addr[r1]
mul  r1, r0, r0
mul  r1, r1, r0
...
st   addr[r2], r0
```

---

### Slide 33 · 执行程序（动画第 1 拍）：执行第 1 条指令

![Slide 33：极简处理器执行程序——第 1 个时钟周期执行 ld 指令](/assets/slides/lec01/slide-33.jpg)

- **第 1 个时钟周期**：指令指针（橙色箭头）指向并高亮第 1 条指令 `ld r0, addr[r1]`，处理器对该加载指令完成取指、译码并执行。

---

### Slide 34 · 执行程序（动画第 2 拍）：执行第 2 条指令

![Slide 34：极简处理器执行程序——第 2 个时钟周期执行第一条 mul 指令](/assets/slides/lec01/slide-34.jpg)

- **第 2 个时钟周期**：橙色箭头顺次推进到第 2 条指令 `mul r1, r0, r0`，处理器执行该乘法指令。

---

### Slide 35 · 执行程序（动画第 3 拍）：执行第 3 条指令

![Slide 35：极简处理器执行程序——第 3 个时钟周期执行第二条 mul 指令](/assets/slides/lec01/slide-35.jpg)

- **第 3 个时钟周期**：橙色箭头继续顺次推进到第 3 条指令 `mul r1, r1, r0`。在单发射极简处理器上，程序严格按照时钟节拍逐条串行推进，每周期仅前进一条指令。

---

### Slide 36 · 阶段小结：回顾计算机的基本工作原理

![Slide 36：阶段小结——计算机程序、指令与状态的核心概念回顾](/assets/slides/lec01/slide-36.jpg)

- **什么是计算机程序？（从处理器视角）**
  - 它是一份等待执行的指令列表（It is a list of instructions to execute!）。
- **什么是指令？**
  - 它描述了处理器要执行的一项操作；执行一条指令通常会修改计算机的状态（Executing an instruction typically modifies the computer's state）。
- **当我们谈论计算机的“状态”（state）时，指的是什么？**
  - 指的是程序数据的当前取值，这些数据保存在**处理器寄存器**或**内存**之中（The values of program data, which are stored in a processor's registers or in memory）。

---

### Slide 37 · 代码示例：计算平方和 `a = x*x + y*y + z*z`

![Slide 37：五条指令的平方和计算程序——真的必须耗时五个时钟周期吗？](/assets/slides/lec01/slide-37.jpg)

考虑一段非常简单的代码：`a = x*x + y*y + z*z`。假设初始时寄存器 `R0 = x`、`R1 = y`、`R2 = z`，编译得到以下 5 条指令的程序：

```asm
1  mul R0, R0, R0
2  mul R1, R1, R1
3  mul R2, R2, R2
4  add R0, R0, R1
5  add R3, R0, R2
```

执行完毕后，寄存器 `R3` 保存程序变量 `a` 的值。

- **思考问题**：这个程序一共有 5 条指令，因此需要 **5 个时钟周期**才能执行完毕，对吗？**我们能做得更快吗？**（Can we do better?）

---

### Slide 38 · 课堂思考：如果一次最多可以执行两条指令？

![Slide 38：双执行单元调度挑战——如何在满足依赖约束下最快完成 5 条指令](/assets/slides/lec01/slide-38.jpg)

- 假设处理器拥有 **2 个执行单元**（Execution Unit 1 与 Execution Unit 2），每个时钟周期最多可以并行执行两条指令（右侧给出 5 个时间步 × 2 个执行单元的空白调度网格）。
- **问题**（Question）：你能否将程序中的这 5 条指令分别指派到两个执行单元与对应时间步，同时满足以下两个条件？
  1. **尊重数据依赖**：如果指令 $X$ 依赖于指令 $Y$ 的计算结果，那么 $X$ 必须在比 $Y$ 更晚的时间步执行；
  2. **耗时最短**：让整个 5 条指令的程序尽可能快地全部完成。

---

### Slide 39 · 双执行单元调度解答：3 个时钟周期完成

![Slide 39：双执行单元最优调度方案——仅需 3 个时钟周期完成全部 5 条指令](/assets/slides/lec01/slide-39.jpg)

将 5 条指令调度到两个执行单元上的最优方案如下表所示，仅需 **3 个时钟周期**（相比串行的 5 周期加速了 $5/3 \approx 1.67\times$）：

| 时间步（time） | Execution Unit 1 | Execution Unit 2 |
| :---: | :--- | :--- |
| **1** | `1. mul R0, R0, R0` | `2. mul R1, R1, R1` |
| **2** | `3. mul R2, R2, R2` | `4. add R0, R0, R1` |
| **3** | `5. add R3, R0, R2` | *（空闲）* |
| **4** | *（已完成）* | *（已完成）* |
| **5** | *（已完成）* | *（已完成）* |

- 注意时间步 2 的精妙之处：由于指令 1 和指令 2 已在第 1 拍完成，指令 4（依赖 `R0` 与 `R1`）在第 2 拍就可以立即与毫不相干的指令 3 并行执行！

---

### Slide 40 · 课堂追问：什么是“尊重程序顺序”？

![Slide 40：课堂追问——并行调度尊重程序顺序究竟意味着什么？](/assets/slides/lec01/slide-40.jpg)

- **问题（QUESTION）**：我们的并行调度“**尊重程序顺序**”（respects program order）究竟意味着什么？（注：幻灯片原文中有小幅笔误 `for our parallel to scheduling to that`，意即并行调度满足程序语义顺序。）
- **提示（Hint）**：程序最终产生的**输出状态**应该满足什么要求？
- **核心含义**：尽管硬件在内部对指令进行了并行甚至乱序执行，但从外部观察到的最终寄存器与内存状态（以及异常行为），必须与**严格按照原程序指令列表逐条顺序执行**所得到的结果完全一致。

---

### Slide 41 · 进一步挑战：如果一次最多可以执行三条指令？

![Slide 41：三执行单元调度挑战——能否在 3 个执行单元上进一步缩短执行时间？](/assets/slides/lec01/slide-41.jpg)

- **如果一次最多能执行三条指令呢？**（What about three instructions at once?）
- 页面将右侧调度网格扩展为 **3 个执行单元**（Execution Unit 1、Execution Unit 2、Execution Unit 3），邀请大家尝试对同一段 5 指令程序 `a = x*x + y*y + z*z` 进行调度，检验是否能比 3 个时钟周期更快。

---

### Slide 42 · 三执行单元调度解答：依然需要 3 个时钟周期

![Slide 42：三执行单元调度方案——第 1 拍并行执行 3 条乘法，但总耗时仍为 3 周期](/assets/slides/lec01/slide-42.jpg)

在 3 个执行单元上调度这 5 条指令的结果如下：

| 时间步（time） | Execution Unit 1 | Execution Unit 2 | Execution Unit 3 |
| :---: | :--- | :--- | :--- |
| **1** | `1. mul R0, R0, R0` | `2. mul R1, R1, R1` | `3. mul R2, R2, R2` |
| **2** | `4. add R0, R0, R1` | *（空闲）* | *（空闲）* |
| **3** | `5. add R3, R0, R2` | *（空闲）* | *（空闲）* |

- **关键发现**：即便增加了第 3 个执行单元，第 1 拍确实同时发射了全部 3 条乘法指令，但第 2 拍和第 3 拍由于指令 4 与指令 5 存在严格的数据依赖链，另外两个执行单元全部处于空闲状态，**总耗时依然是 3 个时钟周期，完全没有进一步提速！**

---

### Slide 43 · 指令级并行（ILP）的数据依赖图分析

![Slide 43：指令级并行（ILP）示例——各层级的并行度从 ILP=3 迅速衰减为 ILP=1](/assets/slides/lec01/slide-43.jpg)

- **指令级并行（Instruction level parallelism, ILP）示例**：`a = x*x + y*y + z*z`（峰值 **ILP = 3**）。
- 图中的有向无环计算依赖图清晰揭示了每个执行层级的瞬时并行度：
  - **第 1 层（ILP = 3）**：三个乘法节点 `x * x`、`y * y`、`z * z` 彼此完全独立，可同时执行；
  - **第 2 层（ILP = 1）**：第一个加法节点（将 `x*x` 与 `y*y` 相加）独自处于关键路径上；
  - **第 3 层（ILP = 1）**：第二个加法节点（将上一步结果与 `z*z` 相加得到最终结果 `a`）同样只能串行执行。
- 因此，该程序受限于长度为 3 的关键路径（Critical Path），即使硬件执行单元无限多，也无法在少于 3 拍的时间内完成。

---

### Slide 44 · 超标量处理器执行（Idea #1）

![Slide 44：核心思路 1——超标量处理器自动发现独立指令并并行执行](/assets/slides/lec01/slide-44.jpg)

- **核心思路 1（Idea #1）——超标量执行**（Superscalar execution）：
  - **处理器自动在指令序列中发现彼此独立的指令，并将它们并行调度到多个执行单元上执行！**（processor automatically finds\* independent instructions in an instruction sequence and executes them in parallel on multiple execution units!）
- 回到 `a = x*x + y*y + z*z` 的 5 指令示例：
  - 在能够检测出指令间不存在依赖关系的超标量处理器上，**指令 1、2、3 可以安全地并行执行**，而不影响程序正确性；
  - 但**指令 4 必须在指令 1 和指令 2 之后执行**；
  - 且**指令 5 必须在指令 4（以及指令 3）之后执行**。
- **页脚注释（\*）**：或者由编译器在编译期静态找出独立指令，并在编译生成的二进制代码中显式编码依赖关系（例如 VLIW 架构）。

---

### Slide 45 · 双发射超标量处理器结构示意

![Slide 45：双发射乱序超标量处理器框图——每周期最多译码并执行两条指令](/assets/slides/lec01/slide-45.jpg)

- **超标量处理器**（Superscalar processor）：**该处理器每个时钟周期最多可以译码并执行两条指令**（This processor can decode and execute up to two instructions per clock）。
- 与第 29 页的极简处理器相比，硬件新增了大量资源与复杂控制逻辑：
  - 顶部新增**乱序执行控制逻辑**（Out-of-order control logic），负责动态检测依赖、重命名寄存器与乱序调度；
  - 配备**两套取指/译码单元**（`Fetch/Decode 1` 与 `Fetch/Decode 2`）；
  - 配备**两个执行单元**（`Exec 1` 与 `Exec 2`）；
  - 底部共享同一个**执行上下文**（Execution Context，即架构寄存器组）。

---

### Slide 46 · 硬件插曲：老款 Intel Pentium 4 处理器微架构

![Slide 46：老款 Intel Pentium 4 CPU 微架构框图及其各功能部件彩色映射](/assets/slides/lec01/slide-46.jpg)

- **硬件插曲：老款 Intel Pentium 4 CPU**（Aside: Old Intel Pentium 4 CPU，图源：http://ixbtlabs.com/articles/pentium4/index.html）。
- 尽管真实商业 CPU 框图看起来无比庞大，但图中用四种彩色边框精准映射了上一页抽象出的核心组件：
  - **橙色框（取指/译码）**：指令译码器（Instruction Decoder）内的 2 个简单指令译码器（Simple Instruction Decoder）+ 1 个复杂指令译码器（Complex Instruction Decoder）；
  - **黄色框（执行单元）**：执行单元（Execution Unit）内并行排列的浮点单元（FPU）、2 个整数单元（Integer Unit）、访存接口单元（Memory Interface Unit），以及旁边的 SIMD 浮点单元；
  - **蓝色框（执行上下文）**：退役寄存器文件（Retirement Register File，即 Intel 架构寄存器）；
  - **黑色框（乱序与推测控制逻辑）**：分支目标缓冲器（Branch Target Buffer）、退役单元（Retirement Unit）与重排序缓冲器（Reorder Buffer / Instruction Pool），再配合寄存器别名表（Register Alias Table）、保留站（Reservation Station）和访存重排序缓冲器（Memory Reorder Buffer）。
- 这张图直观说明：为了在单条指令流中自动榨取极有限的指令级并行，现代超标量 CPU 耗费了海量晶体管去堆砌复杂的控制与调度硬件。

---

### Slide 47 · 一个更复杂的程序示例：数据依赖与控制依赖交织

![Slide 47：更复杂的程序示例——11 条指令的程序列表与指令依赖有向图](/assets/slides/lec01/slide-47.jpg)

左侧为一段包含条件分支的程序指令序列（共 11 条指令，PC 从 `00` 到 `10`，右侧注释标出了各变量的运行期计算值 Computed value）：

```c
// PC  Instruction                  Computed value
// 00  a = 2
// 01  b = 4
// 02  tmp2 = a + b                 // 6
// 03  tmp3 = tmp2 + a              // 8
// 04  tmp4 = b + b                 // 8
// 05  tmp5 = b * b                 // 16
// 06  tmp6 = tmp2 + tmp4           // 14
// 07  tmp7 = tmp5 + tmp6           // 30
// 08  if (tmp3 > 7)
// 09      print tmp3
//     else
// 10      print tmp7
```

- **右侧指令依赖图（Instruction dependency graph）解读**：
  - `00` 指向 `02`；`01` 分别指向 `02`、`04`、`05`；
  - `02` 指向 `03` 与 `06`；`04` 指向 `06`；
  - `05` 和 `06` 共同指向 `07`；
  - `03` 指向条件判断 `08`；
  - 分支指令 `08` 同时控制 `09` 与 `10`（控制依赖），而 `10` 还数据依赖于 `07`。
- **深层启示**：真实程序中不仅存在错综复杂的数据依赖，还充满条件分支（控制依赖）。本例中 `tmp3 = 8 > 7`，实际只会执行 `09` 而不会执行 `10`——意味着乱序处理器为了寻找更多并行指令，往往必须跨越分支进行**推测执行**（Speculative Execution），一旦预测错误或计算出无用分支（如 `04`–`07`），就会浪费宝贵的算力与能耗。

---

### Slide 48 · 超标量执行的边际收益递减

![Slide 48：超标量执行的边际收益递减曲线——每周期发射宽度超过 4 后加速比趋于平缓](/assets/slides/lec01/slide-48.jpg)

- **核心结论**：**一颗每周期能够发射 4 条指令的处理器，就已经榨干了绝大多数可用的指令级并行（ILP）**；再继续把处理器造得更宽（发射更多指令），几乎换不来多少性能提升（Most available ILP is exploited by a processor capable of issuing four instructions per clock; Little performance benefit from building a processor that can issue more）。
- **曲线数据解读**（来源：Culler & Singh，引用自 Johnson 1991）：
  - 横轴为处理器的**指令发射能力**（Instruction issue capability of processor，单位：instructions/clock，范围 0 至 16）；纵轴为**加速比**（Speedup，范围 0 至 3）；
  - 当发射宽度从 1 增至 2 再增至 4 时，加速比从 `1.0` 迅速爬升至约 `1.8` 和 `2.6`；
  - 然而当发射宽度进一步加倍至 8 甚至 16 时，曲线几乎完全躺平，加速比仅仅停留在约 `2.7`–`2.8` 左右。普通串行程序中固有的 ILP 非常有限，单纯加宽单核超标量流水线的道路已经走到尽头。

---

## 4. 摩尔定律、功耗墙与现代并行硬件生态

### Slide 49 · 摩尔定律：微芯片晶体管数量每两年翻一番

![Slide 49：摩尔定律历史趋势图——1970 至 2020 年微芯片晶体管数量指数级增长](/assets/slides/lec01/slide-49.jpg)

本页展示了 Our World in Data 制作的经典**摩尔定律**（Moore's Law）趋势图（作者 Hannah Ritchie & Max Roser，数据来源 Wikipedia）：

- **主标题**：**摩尔定律——微芯片上的晶体管数量每两年翻一番**（Moore's Law: The number of transistors on microchips doubles every two years）。
- **副说明**：摩尔定律描述了集成电路上晶体管数量大约每两年翻一番的经验规律；这一进步对计算领域的其他技术演进（例如处理速度与计算机价格）都产生了深远影响。
- **图表解读**：
  - 横轴为微芯片首次推出的年份（1970 年至 2020 年），纵轴为对数刻度的**晶体管数量**（Transistor count，从 `1,000` 跨越到 `50,000,000,000`）；
  - 从 1971 年仅约 2,300 颗晶体管的 Intel 4004，一路攀升至 2020 年代数百亿颗晶体管的 AMD Epyc Rome、GraphCore GC2 IPU、AWS Graviton2 与 Apple A13 等芯片；
  - 图中在 **1997–2001 年**区间用粉色竖带高亮标出（对应单核超标量微架构如 Pentium II/III/4 的黄金尾声）。尽管晶体管总数仍在继续暴涨，但怎么把这些晶体管转化为程序速度，在 2000 年代发生了根本转折。

---

### Slide 50 · ILP 耗尽与频率缩放终结

![Slide 50：Herb Sutter 经典趋势图——晶体管密度继续攀升，但主频、功耗与 ILP 全面触顶](/assets/slides/lec01/slide-50.jpg)

本页引用了 Herb Sutter 2005 年发表于 Dr. Dobb's Journal 的名篇《免费午餐结束了》（*The Free Lunch is Over*）中的 Intel CPU 趋势图（数据来源：Intel, Wikipedia, K. Olukotun）：

- **四条关键趋势曲线**（横轴 1970–2010 年，纵轴对数刻度，标注了 386、Pentium、Pentium 4 与 Dual-Core Itanium 2 等里程碑）：
  - **绿色方块曲线** = 晶体管密度（Transistor density）：持续保持指数级直线飙升；
  - **深蓝圆点曲线** = 时钟频率（Clock frequency）：在 2003–2005 年附近达到约 3–4 GHz 后急剧拐弯并彻底躺平（红框标注：**处理器时钟频率停止增长 / Processor clock rate stops increasing**）；
  - **浅蓝三角曲线** = 功耗（Power）：同样在 2000 年代中期撞上散热天花板而被迫封顶；
  - **紫红圆点曲线** = 指令级并行度（Instruction-level parallelism, ILP）：早在 2000 年前后即陷入停滞（红框标注：**从 ILP 中已无法获得更多收益 / No further benefit from ILP**）。

---

### Slide 51 · “功耗墙”（The Power Wall）

![Slide 51：CMOS 晶体管功耗公式与各类现代计算设备的典型热设计功耗（TDP）对比](/assets/slides/lec01/slide-51.jpg)

为什么处理器时钟频率无法继续提高？根源在于物理层面的**功耗墙**（The "power wall"）：

- **晶体管消耗的功耗**（Power consumed by a transistor）由两部分组成：
  1. **动态功耗**（Dynamic power）：
     $$
     P_{\text{dynamic}} \propto C \times V^2 \times f \quad (\text{capacitive load} \times \text{voltage}^2 \times \text{frequency})
     $$
  2. **静态功耗**（Static power）：由于漏电流（leakage）的存在，晶体管即使处于非活动状态也会持续消耗电能。
- **高功耗 = 高发热**（High power = high heat）：功耗已成为现代处理器设计中最严苛的约束条件之一（配图展示老式小型散热片与现代庞大风冷散热器的对比，以及一台家用微波炉作为参照）。
- **典型硬件的热设计功耗（TDP）对比**（数据来源：Intel, NVIDIA, Wikipedia, Top500.org）：

| 设备 / 处理器 | 典型功耗（TDP） |
| :--- | :---: |
| **Apple M1 笔记本芯片**（Apple M1 laptop） | **13 W** |
| **Intel Core i9-10900K**（桌面 CPU） | **95 W** |
| **NVIDIA RTX 4090 GPU** | **450 W** |
| **智能手机处理器**（Mobile phone processor） | **0.5 – 2 W**（1/2 - 2 W） |
| **世界最快超级计算机**（World's fastest supercomputer） | **兆瓦级**（megawatts） |
| **标准家用微波炉**（Standard microwave oven，参照） | **900 W** |

---

### Slide 52 · 功耗随主频的非线性激增曲线

![Slide 52：Intel i7-2600K 与 i7-3770K 在 1.6 GHz 至 5.0 GHz 间的动态与静态功耗实测柱状图](/assets/slides/lec01/slide-52.jpg)

- **核心物理机制**：
  - 动态功耗 $P_{\text{dynamic}} \propto \text{capacitive load} \times \text{voltage}^2 \times \text{frequency}$；
  - 静态功耗源于漏电流，晶体管不工作也在耗电；
  - **处理器所能稳定运行的最高时钟频率取决于核心电压**（Maximum allowed frequency determined by processor's core voltage）——想要把频率拉得更高，就必须同步抬高工作电压 $V$；由于功耗与 $V^2 \times f$ 成正比，频率提升会引发功耗的**超线性（近似三次方级）暴涨**！
- **实测图表解读**（图源：AnandTech 论坛用户 “Idontcare”）：
  - 对比了 Intel Core i7-2600K（红/橙柱）与更先进制程的 i7-3770K（亮绿/深绿柱）在 **1.6 GHz 至 ~5.0 GHz** 主频范围内的 CPU 功耗（堆叠展示底部静态功耗与上部动态功耗）；
  - 在 1.6 GHz 时总功耗仅约 15–20 W；当频率超过 3.6–4.0 GHz 后曲线陡然上扬，接近 5.0 GHz 时 i7-3770K 飙升至约 180 W，i7-2600K 更是突破 **225 W**，同时静态漏电功耗也随电压和温度同步急剧膨胀。

---

### Slide 53 · 单核性能停滞与“免费午餐终结”

![Slide 53：单核性能缩放几乎归零——硬件转向多核与专用单元，软件必须走向并行](/assets/slides/lec01/slide-53.jpg)

- **单指令流性能的增长速率已大幅下滑（几乎降为零）**（The rate of single-instruction stream performance scaling has decreased, almost to zero）：
  1. **频率缩放受限于功耗**（Frequency scaling limited by power）；
  2. **指令级并行（ILP）已被榨干**（ILP scaling tapped out）。
- **硬件架构师的新出路**：
  - 如今架构师通过**增加更多能够并行运行的执行单元**来打造更快的处理器；
  - 或者增加**面向特定任务的专用硬件单元**（例如图形渲染、音视频编解码等）。
- **对软件开发者的终极宣告**：
  - **软件必须被编写为并行程序，才能收获性能提升。软件开发者的免费午餐彻底结束了！**（Software must be written to be parallel to see performance gains. No more free lunch for software developers!）
- 右侧再次附上 Herb Sutter 2005 年的趋势图（绿色：晶体管密度；深蓝：时钟频率；浅蓝：功耗；紫红：ILP）作为印证。

---

### Slide 54 · 多核 CPU 实例：Intel Comet Lake 10 核 Core i9

![Slide 54：Intel 第 10 代 Comet Lake Core i9 十核处理器硅片内核照片与核心分布](/assets/slides/lec01/slide-54.jpg)

- **多核 CPU 示例**（Example: multi-core CPU）：**Intel “Comet Lake” 第 10 代 Core i9 十核 CPU（2020）**。
- 芯片硅片显微图（Die Shot）中以 10 个白色方框清晰标出了呈上下两排、每排 5 个整齐排列的 **Core 1 至 Core 10**，直观展示了晶体管预算如何从“造一个巨无霸单核”转向“在同一块硅片上复制多个独立 CPU 核心”（图右侧大片区域为集成显卡，左侧为内存控制器与 I/O 接口）。

---

### Slide 55 · 本课程你将学到的硬核技能之一：榨干多核 CPU

![Slide 55：课程预告——作业 1 在四核 Intel CPU 上利用多核、AVX SIMD 与超线程实现 32–40 倍加速](/assets/slides/lec01/slide-55.jpg)

- **你将在本课程学到的核心能力之一**：
  - **如何编写能够高效利用现代多核 CPU 全部资源的代码**（How to write code that efficiently uses the resources in a modern multi-core CPU）。
- **实战案例：即将发布的编程作业 1（Assignment 1）**：
  - 运行平台：一颗**四核 Intel CPU**，具备：
    - **4 个 CPU 核心**（Four CPU cores）；
    - **AVX SIMD 向量指令 + 超线程**（AVX SIMD vector instructions + hyper-threading）——红色批注指出：“**我们下次课就会深入讲解这些术语！**”（We'll talk about these terms next time!）
  - 基准性能（Baseline）：使用 `-O3` 最高优化级别编译的单线程 C 程序；
  - 充分调用该 CPU 上所有并行执行资源后的并行化版本：**快约 32–40 倍（~32-40x faster!）**
- 右下角配图为经典的 **Mandelbrot 分形集合**灰度渲染图（即 Assignment 1 的核心计算负载之一）。

---

### Slide 56 · 高端桌面/工作站多核实例：AMD Ryzen Threadripper 3990X

![Slide 56：AMD Ryzen Threadripper 3990X 64 核处理器封装与 Chiplet 芯粒拓扑图](/assets/slides/lec01/slide-56.jpg)

- **AMD Ryzen Threadripper 3990X**：**64 核心，主频 4.3 GHz**。
- 左侧为处理器实物封装，右侧为多芯粒（Chiplet）封装拓扑图：
  - 幻灯片右侧红色箭头标注文字写作“Four 8-core chiplets”（注：此处为原幻灯片沿用 32 核型号时的笔误，实际图中清晰绘制了上下各 4 颗、共 **8 颗 7nm CCD**，每颗 CCD 含 8 个核心，合计 $8 \times 8 = 64$ 个核心）；
  - 中央是一颗 **12nm I/O Die**，左右各引出双通道 DDR4 内存接口（2CH DDR4），上下各引出 32 通道 PCIe Gen 4 总线，通过高速互连将 8 颗计算芯粒整合在同一封装内。

---

### Slide 57 · 大规模并行 GPU 实例：NVIDIA AD102（RTX 4090）

![Slide 57：NVIDIA AD102 GPU（GeForce RTX 4090）硅片图——760 亿晶体管与 144 个 SM 计算阵列](/assets/slides/lec01/slide-57.jpg)

- **NVIDIA AD102 GPU**——**GeForce RTX 4090（2022）**。
- **硬件规模**：
  - **760 亿颗晶体管**（76 billion transistors）；
  - **18,432 个 FP32 单精度浮点乘法器**（18,432 fp32 multipliers），被组织为 **144 个处理块**，称为**流式多处理器**（144 processing blocks, called SMs）。
- 右侧硅片图直观呈现了高度规整、大规模重复排列的 SM 计算阵列（左下角用 6 个白色方框高亮了一列 SM 模块），与通用 CPU 相比，GPU 将绝大部分芯片面积都投入了高吞吐的并行算术运算单元。

---

### Slide 58 · GPU 加速的超级计算：Frontier 超算

![Slide 58：美国橡树岭国家实验室 Frontier 超级计算机机柜群与系统配置](/assets/slides/lec01/slide-58.jpg)

- **GPU 加速的超级计算**（GPU-accelerated supercomputing）。
- **Frontier**（部署于美国能源部橡树岭国家实验室 Oak Ridge National Lab，2022 年秋季位列全球超算榜首）：
  - **9,472 颗 64 核 AMD CPU**（总计 **606,208 个 CPU 核心**）；
  - **37,888 颗 AMD Radeon GPU**；
  - 整机功耗高达 **21 兆瓦**（21 Megawatts）！

---

### Slide 59 · 移动端的并行处理：Apple A15 Bionic

![Slide 59：Apple A15 Bionic 芯片解剖图——大小核异构 6 核 CPU 与 5 块 GPU](/assets/slides/lec01/slide-59.jpg)

- **移动端并行处理**（Mobile parallel processing）：**功耗约束同样深刻影响着移动系统的设计**（Power constraints also heavily influence the design of mobile systems）。
- **Apple A15 Bionic**（搭载于 iPhone 13 与 iPhone 14，图源：TechInsights Inc.）：
  - **150 亿颗晶体管**（15 billion transistors）；
  - **6 核 CPU**，采用异构大小核设计：
    - **2 个“大”CPU 核心**（2 "big" CPU cores，图中标注为 `CPU 1`，性能核）；
    - **4 个“小”CPU 核心**（4 "small" CPU cores，图中标注为 `CPU 2`，能效核）；
  - **多核 GPU**：图中顶部箭头标出 **5 个 GPU 模块**（5 GPU blocks）；
  - 硅片解剖图中同时清晰可见两大块 L3 缓存（L3 cache）、各 CPU 集群专属缓存以及底部的 16 核神经引擎（NPU）阵列。

---

### Slide 60 · 嵌入式与低成本并行平台：Raspberry Pi 3

![Slide 60：Raspberry Pi 3 树莓派单板计算机——四核 ARM A53 CPU](/assets/slides/lec01/slide-60.jpg)

- **移动端/嵌入式并行处理**（Mobile parallel processing）。
- **Raspberry Pi 3**（树莓派 3）：搭载一颗**四核 ARM Cortex-A53 CPU**（Quad-core ARM A53 CPU）。即便是售价仅几十美元的微型教学开发板，也早已全面进入多核并行时代。

---

## 5. 为什么需要效率：能耗约束与领域专用硬件

### Slide 61 · 核心转折：现代软件不仅要并行，更必须高效

![Slide 61：核心转折——现代计算中的软件不能仅仅并行，还必须高效](/assets/slides/lec01/slide-61.jpg)

- **但在现代计算中，软件绝不能仅仅满足于“并行”……**（But in modern computing, software must be more than just parallel...）
- **它还必须高效！**（**IT MUST ALSO BE EFFICIENT**）

---

### Slide 62 · 课堂发问：所有计算领域最关切的共同问题是什么？

![Slide 62：课堂发问——划掉“移动”改为“所有”计算领域的头号关切是什么？](/assets/slides/lec01/slide-62.jpg)

- **问（Q）**：~~移动~~ **所有**计算领域中一个极其重大的关切是什么？（What is a big concern in ~~mobile~~ **all** computing?）
- 幻灯片用醒目的红线划掉了 “mobile”，在其上方改写为红色的 **all**——强调接下来的答案绝不只是手机的痛点，而是从手机到数据中心、从边缘端到超算的共同生死线。

---

### Slide 63 · 揭晓答案：功耗（Power）

![Slide 63：答案揭晓——功耗（Power）](/assets/slides/lec01/slide-63.jpg)

- **答（A）**：**功耗（Power）**。

---

### Slide 64 · 节省功耗的两大核心理由

![Slide 64：节省功耗的两大理由——固定时间内跑出更高性能，或以足够性能运行更长时间](/assets/slides/lec01/slide-64.jpg)

节省功耗（提升能效）最终服务于两个截然不同却同样关键的工程目标：

1. **在固定时间内以更高性能运行**（Run at *higher performance* for a *fixed* amount of time）：
   - **功耗 = 发热**（Power = heat）；
   - 如果芯片过热，就必须被迫**降频降温**（clocked down to cool off）\*；因此单位计算的功耗越低，在相同散热上限下能爆发出的持续性能就越高。
2. **以足够的性能运行更长时间**（Run at *sufficient performance* for a *longer* amount of time）：
   - **功耗 = 电池续航**（Power = battery）；
   - 更长的电池续航是移动设备极受追捧的核心特性。

> \*页脚补充说明：另一个现实原因是，发热更严重的系统需要付出更高昂的**散热与制冷成本**（hotter systems cost more to cool），这在大型数据中心中尤为致命。

---

### Slide 65 · 智能手机电池容量实例：Apple iPhone 13

![Slide 65：智能手机能耗约束实例——Apple iPhone 13 电池容量仅 12.4 瓦时](/assets/slides/lec01/slide-65.jpg)

- **智能手机实例**（Mobile phone example）：**Apple iPhone 13**。
- 电池容量仅为 **3227 mAh**（毫安时），折合能量仅 **12.4 Wh**（瓦时 / Watt hours）。
- 要让这块仅 12.4 瓦时的电池支撑一整天的高清拍摄、神经网络推理、游戏渲染与无线通信，每一毫瓦功耗都必须精打细算。

---

### Slide 66 · 专用硬件在移动系统中无处不在：再看 Apple A15

![Slide 66：专用处理单元在移动系统中的普及——Apple A15 芯片的异构专用加速器全景](/assets/slides/lec01/slide-66.jpg)

- **专用处理在移动系统中无处不在**（Specialized processing is ubiquitous in mobile systems）。
- 再次审视 **Apple A15 Bionic**（iPhone 13、14，150 亿晶体管，图源：TechInsights Inc.），通用 CPU 核心只占硅片面积的一小部分，芯片上集成了大量高度特化的专用引擎：
  - **6 核 CPU**（注：本页原幻灯片红字误植为 `6-core GPU`，结合缩进子项与第 59 页可知实为 6 核 CPU）：
    - **2 个“大”CPU 核心**（2 "big" CPU cores）；
    - **4 个“小”CPU 核心**（4 "small" CPU cores）；
  - **苹果自研多核 GPU**（Apple-designed multi-core GPU）；
  - **用于深度神经网络加速的神经引擎（Neural Engine / NPU）** +
  - **图像/视频编解码专用处理器**（Image/video encode/decode processor） +
  - **运动传感器协处理器**（Motion / sensor processor）。
- 将特定高频任务交给专用硬件执行，比在通用 CPU 上用软件跑同样的算法能效高出几个数量级。

---

### Slide 67 · 课程核心趋势：并行 + 专用硬件

![Slide 67：课程核心趋势——并行多核与专用硬件协同实现高能效](/assets/slides/lec01/slide-67.jpg)

- **并行 + 专用硬件**（Parallel + specialized HW）：
  - **实现高效率将是本课程贯穿始终的核心主题**（Achieving high efficiency will be a key theme in this class）；
  - 我们将探讨现代计算机系统不仅如何调动**大量并行处理单元**，还如何借助**专用处理单元**（specialized processing units）来达到极高水平的能效（power efficiency）。

---

### Slide 68 · 数据中心级应用的硬件专用化：Google TPU Pod

![Slide 68：数据中心级专用加速——Google TPU Pod 机柜集群](/assets/slides/lec01/slide-68.jpg)

- **面向数据中心级应用的专用化**（Specialization for datacenter-scale applications）。
- 图中展示了大规模互联的 **Google TPU Pods** 机柜阵列（A、B、C、D 四列机架通过密集的高速线缆互联，图源：TechInsights Inc.）：
  - **TPU = Tensor Processing Unit（张量处理单元）**：专为机器学习计算打造的领域专用处理器（specialized processor for ML computations）。

---

### Slide 69 · 加速深度神经网络训练与推理的专用硬件百花齐放

![Slide 69：各类加速 DNN 推理与训练的专用硬件——TPU3、IPU、Apple Neural Engine、Trainium、Ampere GPU、Cerebras 与 SambaNova](/assets/slides/lec01/slide-69.jpg)

- **用于加速深度神经网络（DNN）推理与训练的专用硬件**（Specialized hardware to accelerate DNN inference/training）。
- 页面展示了七款极具代表性的 AI 加速芯片与板卡：
  1. **Google TPU3**（液冷散热板卡）；
  2. **GraphCore IPU**（智能处理单元及整机刀片）；
  3. **Apple Neural Engine**（图中展示集成神经引擎的 Apple A16 芯片封装）；
  4. **AWS Trainium**（亚马逊云自研机器学习训练加速卡）；
  5. **Ampere GPU with Tensor Cores**（搭载张量核心的 NVIDIA Ampere 架构数据中心 GPU）；
  6. **Cerebras Wafer Scale Engine**（整片晶圆级巨型 AI 芯片）；
  7. **SambaNova Cardinal SN10**（可重构数据流架构 AI 芯片）。

---

## 6. 高效数据访问：内存抽象、访存停顿、缓存层级与数据搬运能耗

### Slide 70 · 本讲金句：高效处理的本质在于高效访问数据

![Slide 70：核心洞察——实现高效处理几乎总是归结为高效地访问数据](/assets/slides/lec01/slide-70.jpg)

> **实现高效处理，几乎总是归结为高效地访问数据。**
> （Achieving efficient processing almost always comes down to accessing data efficiently.）

---

### Slide 71 · 什么是内存？

![Slide 71：什么是内存——处理器与内存之间双向通信的抽象示意](/assets/slides/lec01/slide-71.jpg)

- **什么是内存？**（What is memory?）
- 图中左侧为 Intel Core i9 X-series 处理器，右侧为一个标有 `Memory` 的矩形抽象块，中间以双向箭头相连——在程序员最基础的心智模型里，内存就是一块可供处理器读写的统一存储空间。

---

### Slide 72 · 程序的内存地址空间抽象

![Slide 72：程序的内存地址空间——按字节编址的线性字节数组及其示例表](/assets/slides/lec01/slide-72.jpg)

- **计算机的内存被组织为一个字节数组**（A computer's memory is organized as an array of bytes）。
- **每个字节由它在内存中的“地址”唯一标识**（即它在这个数组中的下标位置；本课默认内存按**字节编址** / byte-addressable）。
- 结合右侧 32 字节（合法地址范围 `0x0` 至 `0x1F`）的内存示例表，页面用红字高亮了两个读数实例：
  - **“存储在地址 `0x8` 处的字节数值为 `32`。”**（The byte stored at address 0x8 has the value 32.）
  - **“存储在地址 `0x10`（十进制 16）处的字节数值为 `128`。”**（The byte stored at address 0x10 (16) has the value 128.）

右侧完整的内存地址空间示意表如下：

| 地址（Address） | 数值（Value） | 地址（Address） | 数值（Value） |
| :---: | :---: | :---: | :---: |
| `0x0` | `16` | `0x9` | `48` |
| `0x1` | `255` | `0xA` | `255` |
| `0x2` | `14` | `0xB` | `255` |
| `0x3` | `0` | `0xC` | `255` |
| `0x4` | `0` | `0xD` | `0` |
| `0x5` | `0` | `0xE` | `0` |
| `0x6` | `6` | `0xF` | `0` |
| `0x7` | `0` | **`0x10`** | **`128`** |
| **`0x8`** | **`32`** | `...` / `0x1F` | `...` / `0` |

---

### Slide 73 · Load 指令：访问内存内容

![Slide 73：Load 指令示例——从寄存器 R2 指向的内存地址 0xff681080 加载数值 42 至 R0](/assets/slides/lec01/slide-73.jpg)

- **加载（Load）：用于访问内存内容的指令**（Load: an instruction for accessing the contents of memory）。
- 在 Kayvon 教授的极简处理器上演示指令 `ld R0 <- mem[R2]`：
  - **语义**：“请从寄存器 `R2` 所保存的地址开始，读取内存中连续 4 个字节组成的数值，并将该数值放入寄存器 `R0`。”
- **执行前状态**：
  - 处理器寄存器：`R0: 96`、`R1: 64`、`R2: 0xff681080`（红色高亮）、`R3: 0x80486412`；
  - 内存（Memory）中的 4 字节对齐字内容：
    - `0xff68107c`: `1024`
    - `0xff681080`: **`42`**（红色高亮，即本次将被加载进 `R0` 的值）
    - `0xff681084`: `32`
    - `0xff681088`: `0`

---

### Slide 74 · 核心术语：内存访问延迟（Memory Access Latency）

![Slide 74：核心术语——内存访问延迟的定义与数据请求往返耗时示意](/assets/slides/lec01/slide-74.jpg)

- **内存访问延迟**（Memory access latency）：
  - 定义：**内存系统向处理器提供所需数据所花费的时间**（The amount of time it takes the memory system to provide data to the processor）；
  - 典型量级示例：**100 个时钟周期**（100 clock cycles）或 **100 纳秒**（100 nsec）。
- 下方示意图展示了处理器发出数据请求（Data request）到内存返回数据的漫长传输过程（课堂中常将 100 纳秒按人类尺度放大类比为“延迟约 2 秒” / `Latency ~ 2 sec`，以便直观感受等待内存的漫长）。

---

### Slide 75 · 处理器停顿（Stalls）

![Slide 75：处理器停顿（Stalls）——因数据依赖与数百周期访存延迟导致指令流卡住](/assets/slides/lec01/slide-75.jpg)

- **什么是停顿（Stalls）？**
  - 当指令流中的后续指令依赖于某条尚未执行完毕的先前指令，导致处理器无法继续运行下一条指令（无法推进计算进度）时，就称处理器发生了**停顿**（stalls）。
- **访问内存是引发处理器停顿的主要根源**：

```asm
ld  r0, mem[r2]
ld  r1, mem[r3]
add r0, r0, r1
```

- **数据依赖制约**：必须等到 `mem[r2]` 和 `mem[r3]` 的数据真正从内存加载完成之后，才能执行 `add` 指令。
- **访存耗时可达数百个时钟周期**（Memory access times ~ 100's of cycles）：
  - 内存的“访问时间”（access time）本质上就是对**延迟**（latency）的度量。在漫长的数百周期内，高速算术单元只能干等数据到来。

---

### Slide 76 · 引入缓存：回到处理器与内存的基本抽象

![Slide 76：什么是缓存（上）——处理器通过 load/store 指令读写线性内存数组的回顾](/assets/slides/lec01/slide-76.jpg)

- **什么是缓存？**（What are caches?）
- 回顾先前的理想化抽象模型（图中下方为处理器，上方为 32 字节的内存地址表）：
  - 内存只是一个按地址索引的数值数组；
  - 处理器通过 **加载（load）** 指令将数据从内存搬入寄存器，并通过 **存储（store）** 指令将数据从寄存器写回内存。

---

### Slide 77 · 什么是缓存：隐藏在内存抽象背后的片上高速副本

![Slide 77：什么是缓存（下）——片上数据缓存以缓存行为粒度保存 DRAM 中部分数据的副本](/assets/slides/lec01/slide-77.jpg)

- **核心原则（红字强调）**：**缓存是一项硬件实现细节，它不会改变程序的输出结果，只影响程序的运行性能**（A cache is a hardware implementation detail that does not impact the output of a program, only its performance）。
- **缓存的本质**：缓存是位于处理器芯片内部的**片上存储**（on-chip storage），用于维护主存（DRAM）中一小部分数据值的副本。
- **性能收益**：如果某个地址的数据已经保存在“缓存中”，处理器对该地址执行 load/store 的速度会远远快于数据仅存在于片外 DRAM 时的速度。
- **缓存行粒度**（Caches operate at the granularity of "cache lines"）：
  - 缓存并不是逐个字节单独存取的，而是以连续块——**缓存行**（cache line）为基本单位；
  - 在本页图示的**内存抽象底层实现**（Implementation of memory abstraction）中，处理器芯片内部的**数据缓存**（Data Cache）：
    - 总容量为 **2 个缓存行**（2 lines）；
    - 每条缓存行保存 **4 个字节**（4 bytes）的数据。
  - 当前数据缓存中存有两条缓存行，分别通过红色箭头映射自 DRAM 中的两段连续区域：

| 行起始地址（Line Address） | 行内 4 字节数据（Values in line） | 对应 DRAM 地址区间 |
| :---: | :---: | :---: |
| `0x4` | `0`, `0`, `6`, `0` | `0x4` – `0x7` |
| `0xC` | `255`, `0`, `0`, `0` | `0xC` – `0xF` |

---

### Slide 78 · 处理器如何决定把哪些数据留在缓存里？

![Slide 78：缓存替换策略简介——直接映射、组相联、缓存行与 LRU 替换策略](/assets/slides/lec01/slide-78.jpg)

- **缓存组织细节超出了本课程范围**，但教授建议课后自行检索了解以下经典计算机体系结构术语：
  - **直接映射缓存**（Direct mapped cache）
  - **组相联缓存**（Set-associative cache）
  - **缓存行**（Cache line）
- **本课使用的简化心智模型**：
  - 现阶段只需假设，一块容量为 $N$ 字节的缓存会保存**最近访问过的 $N$ 个地址**对应的数据；
  - 采用 **LRU 替换策略**（Least Recently Used，最近最少使用）：当缓存已满、需要为新数据腾出空间时，淘汰（驱逐）掉缓存中**距离上次访问时间最久远**的那条数据。

---

### Slide 79 · 缓存示例 1：空间局部性与时间局部性

![Slide 79：缓存示例 1——8 字节容量、4 字节缓存行、LRU 策略下的命中与冷缺失推演](/assets/slides/lec01/slide-79.jpg)

假设内存中有 16 字节数组，按 4 字节划分为 4 条缓存行：`Line 0x0`（`0x0`–`0x3`，红框）、`Line 0x4`（`0x4`–`0x7`，蓝框）、`Line 0x8`（`0x8`–`0xB`，绿框）、`Line 0xC`（`0xC`–`0xF`，紫框）。缓存配置为：**总容量 8 字节**、**4 字节缓存行**（可容纳 **2 条缓存行**）、**LRU 替换策略**。

按时间顺序访问以下 8 个地址，缓存动作与加载完成后的状态演变如下：

| 访问地址 | 缓存动作（Cache action） | 加载完成后缓存状态（Cache state） |
| :---: | :--- | :--- |
| `0x0` | **冷缺失（cold miss）**，加载 `Line 0x0` | `[0x0]` |
| `0x1` | **命中（hit）** | `[0x0]` |
| `0x2` | **命中（hit）** | `[0x0]` |
| `0x3` | **命中（hit）** | `[0x0]` |
| `0x2` | **命中（hit）** | `[0x0]` |
| `0x1` | **命中（hit）** | `[0x0]` |
| `0x4` | **冷缺失（cold miss）**，加载 `Line 0x4` | `[0x0]`, `[0x4]` |
| `0x1` | **命中（hit）** | `[0x0]`, `[0x4]` |

- **该访问序列体现了两种形式的“数据局部性”（data locality）**：
  - **空间局部性**（Spatial locality）：按缓存行粒度加载数据时，会顺带“预加载”同一缓存行内相邻地址的数据，从而使随后对同一行内**不同地址**的访问（如访问 `0x0` 后的 `0x1`、`0x2`、`0x3`）全部触发缓存命中；
  - **时间局部性**（Temporal locality）：在较短时间内对**同一地址**的反复访问（如再次访问 `0x2`、`0x1`）直接命中缓存。

---

### Slide 80 · 缓存示例 2：顺序扫描超出缓存容量引发的容量缺失

![Slide 80：缓存示例 2——顺序扫描全部 16 字节后重访 0x0 触发 LRU 驱逐与容量缺失](/assets/slides/lec01/slide-80.jpg)

在完全相同的 8 字节双行 LRU 缓存配置下，顺序遍历整个 16 字节数组（`0x0` 至 `0xF`），然后回到开头再次访问 `0x0`：

| 访问地址 | 缓存动作（Cache action） | 加载完成后缓存状态（Cache state） |
| :---: | :--- | :--- |
| `0x0` | **冷缺失（cold miss）**，加载 `0x0` | `[0x0]` |
| `0x1` – `0x3` | 连续 3 次 **命中（hit）** | `[0x0]` |
| `0x4` | **冷缺失（cold miss）**，加载 `0x4` | `[0x0]`, `[0x4]` |
| `0x5` – `0x7` | 连续 3 次 **命中（hit）** | `[0x0]`, `[0x4]` |
| `0x8` | **冷缺失（cold miss）**，加载 `0x8`（**驱逐 `0x0`**） | `[0x8]`, `[0x4]` |
| `0x9` – `0xB` | 连续 3 次 **命中（hit）** | `[0x8]`, `[0x4]` |
| `0xC` | **冷缺失（cold miss）**，加载 `0xC`（**驱逐 `0x4`**） | `[0x8]`, `[0xC]` |
| `0xD` – `0xF` | 连续 3 次 **命中（hit）** | `[0x8]`, `[0xC]` |
| `0x0` | **容量缺失（capacity miss）**，重新加载 `0x0`（**驱逐 `0x8`**） | `[0x0]`, `[0xC]` |

- **关键现象**：最后一次访问 `0x0` 时，虽然之前已经加载过它，但由于工作集大小（16 字节）超过了缓存总容量（8 字节），`Line 0x0` 在访问 `0x8` 时就已被 LRU 策略驱逐出去，因此不得不承受一次昂贵的**容量缺失**（capacity miss）。

---

### Slide 81 · 缓存缩短访存停顿（降低延迟并提升带宽）

![Slide 81：缓存如何缩短停顿——降低最近访问数据的访存延迟并提供高带宽](/assets/slides/lec01/slide-81.jpg)

- **缓存缩短停顿时间（降低内存访问延迟）**（Caches reduce length of stalls / reduce memory access latency）：
  - 当处理器访问的数据**常驻于缓存中**（resident in caches）时，处理器能够以极高的效率全速运行；
  - 当处理器访问**最近刚刚访问过的数据**时，缓存能够大幅降低内存访问延迟！\*
- **页脚补充注释（\*）**：**缓存同时还能提供极高的数据传输带宽**（Caches also provide high bandwidth data transfer）。

---

### Slide 82 · 现代计算机复杂的多级缓存层级实现

![Slide 82：现代计算机线性内存抽象的复杂底层实现——L1、L2、L3 多级缓存与 DRAM 层级结构](/assets/slides/lec01/slide-82.jpg)

- **现代计算机上线性内存地址空间抽象的底层实现极其复杂**（The implementation of the linear memory address space abstraction on a modern computer is complex）。
- 表面上只是一条简单的指令——“**将地址 X 处存储的数值加载到寄存器 R0**”（load the value stored at address X into register R0），在硬件底层却可能触发跨越**多级数据缓存**乃至**片外 DRAM** 的一系列复杂查找、缺失处理与数据回填操作（图中三条红色箭头分别指向片内 L1/L2、片上共享 L3 与片外 DRAM 内存条）。
- **典型硬件组织——多级缓存层级结构**（hierarchy of caches）：
  - **一级缓存 L1 cache**：如 **32 KB**（紧贴处理器核心内部）；
  - **二级缓存 L2 cache**：如 **256 KB**（位于处理器核心内部，紧邻 L1）；
  - **三级缓存 L3 cache**：如 **20 MB**（容量更大，通常跨核心共享）；
  - **主存 DRAM**：如 **64 GB**（片外内存条，通过内存总线与芯片相连）。
- **永恒的物理权衡规律**：
  - 越靠近处理器、容量越小的缓存 $\rightarrow$ **延迟越低**（Smaller capacity caches near processor $\rightarrow$ lower latency）；
  - 距离越远、容量越大的存储层级 $\rightarrow$ **延迟越高**（Larger capacity caches farther away $\rightarrow$ larger latency）。

---

### Slide 83 · 各存储层级的数据访问延迟实测（Kaby Lake CPU）

![Slide 83：Intel Kaby Lake CPU（4 GHz）各级缓存与 DRAM 的访问延迟柱状图对比](/assets/slides/lec01/slide-83.jpg)

以 **4 GHz 主频的 Intel Kaby Lake CPU** 为例，数据在不同存储层级中的访问延迟（单位：时钟周期）呈现出惊人的鸿沟：

| 数据所在位置 | 访问延迟（4 GHz 下的时钟周期数） | 相对 L1 缓存延迟倍数 |
| :--- | :---: | :---: |
| **L1 缓存**（Data in L1 cache） | **4 cycles** | $1\times$ |
| **L2 缓存**（Data in L2 cache） | **12 cycles** | $3\times$ |
| **L3 缓存**（Data in L3 cache） | **38 cycles** | $9.5\times$ |
| **主存 DRAM（最佳情况）**（Data in DRAM, best case） | **~248 cycles** | **$62\times$** |

- 图中红色横向条形图直观拉开了视觉差距：从 L1 命中的短短 4 周期，到访问片外 DRAM 最佳情况下仍需约 **248 周期**，相差超过 **60 倍**。

---

### Slide 84 · 数据搬运的高昂能耗代价

![Slide 84：数据搬运的巨大能耗开销——算术运算、片上 SRAM 与片外移动 DRAM 能耗量级对比](/assets/slides/lec01/slide-84.jpg)

- **现代系统设计的黄金经验法则**：**永远设法减少计算机中的数据搬运量**（always seek to reduce amount of data movement in a computer）。
- **数量级估算参考**（“Ballpark” numbers，来源：Bill Dally [NVIDIA]、Tom Olson [ARM]）：

| 操作类型 | 单次能耗估算 | 相对整数运算倍率 |
| :--- | :---: | :---: |
| **整数运算**（Integer op）\* | **~1 pJ** | $1\times$ |
| **浮点运算**（Floating point op）\* | **~20 pJ** | $20\times$ |
| **从片上 1 mm 处小型本地 SRAM 读取 64 bits** | **~26 pJ** | $26\times$ |
| **从低功耗移动 DRAM（LPDDR）读取 64 bits** | **~1200 pJ** | **$1,200\times$** |

> \*注：算术运算能耗仅计算执行逻辑运算本身的能量，未计入指令译码、从寄存器读取操作数等额外控制开销。

- **上述物理数据带来的系统级深刻含义**（Implications）：
  - 仅以 **10 GB/sec** 的速率从内存读取数据，就会消耗约 **1.6 瓦**（1.6 watts）的功率；
  - 而一台智能手机上**整个移动 GPU 的全部功耗预算大约只有 1 瓦（~1 watt）**（别忘了手机同时还在运行 CPU、点亮屏幕、维持无线通信射频模块等）；
  - 电池容量参照：iPhone 6 电池约为 **7 瓦时（7 watt-hours）**（注：Kayvon 教授的 MacBook Pro 笔记本电脑电池为 **99 瓦时**）；
  - **终极结论**：**充分挖掘数据局部性至关重要（Exploiting locality matters!!!）**——算术运算早已廉价到近乎免费，真正烧掉电量与拖垮性能的元凶是跨层级的数据搬运！

---

## 7. 本讲总结与行动号召

### Slide 85 · 全讲总结（Summary）

![Slide 85：全讲总结——单核增长停滞、并行编程挑战、数据搬运洞察与释放现代硬件潜能](/assets/slides/lec01/slide-85.jpg)

- **单控制流（单线程）性能的提升已经极其缓慢**（Single-thread-of-control performance is improving very slowly）：
  - 要想让程序显著变快，程序必须利用**多个处理单元**或**专用处理硬件**；
  - 这意味着你必须学会如何推理、分析并编写**并行且高效的代码**（parallel and efficient code）。
- **编写并行程序极具挑战性**（Writing parallel programs can be challenging）：
  - 需要系统掌握**问题划分**（problem partitioning）、**通信**（communication）与**同步**（synchronization）；
  - 深入了解底层机器特性至关重要——**尤其是透彻理解数据搬运（data movement）！**
- **课程期待**：
  - 相信通过这门课的学习，你会惊喜地发现：**只要懂得高效驾驭，现代计算机所蕴含的计算威力远远超乎你的想象！**（I suspect you will find that modern computers have tremendously more processing power than you might realize, if you just use it efficiently!）

---

### Slide 86 · 欢迎来到 CS149！（本周行动目标）

![Slide 86：欢迎来到 CS149——本周四前找到你的编程搭档](/assets/slides/lec01/slide-86.jpg)

- **欢迎来到 CS149！**（Welcome to CS149!）
- **从现在到本周四的目标**：**为自己找一位编程搭档！**（Your goal between now and Thursday: Find yourself a partner!）
  - （别忘了，如果你找不到，课程组可以帮你匹配！）
- 页面下方再次展示两位授课教师 **Prof. Kayvon** 与 **Prof. Olukotun** 的肖像，正式开启 Stanford CS149 并行计算之旅。
