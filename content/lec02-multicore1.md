本讲是 Stanford CS149（Fall 2025）第 2 讲《现代多核处理器（上）》（*A Modern Multi-Core Processor, Part I*，对应官方幻灯片共 108 页）的**逐页全量中文精译与深度解析**。课程从软件工程师的视角切入计算机体系结构，先回顾程序指令流、处理器基本组成、超标量执行以及内存与多级缓存机制，再系统剖析现代并行处理器实现高吞吐量的三大核心架构思想——**多核并行**（Multi-Core）、**SIMD 向量执行**（Single Instruction, Multiple Data）与**硬件多线程延迟隐藏**（Hardware Multi-Threading），并以 Intel Skylake/Kaby Lake CPU 与 NVIDIA V100 GPU 为例呈现完整芯片图景，最后通过一组渐进式架构演进复盘图将全讲知识融会贯通。

---

## 一、基础回顾：程序、处理器与超标量执行（Slides 001–011）

### Slide 001 · 课程标题与今日座位图

![Slide 001：Lecture 2 封面与今日座位图（Lecture 2: A Modern Multi-Core Processor (Part I)）](/assets/slides/lec02/slide-001.jpg)

- **课程标题**：第 2 讲《现代多核处理器（上）》（*Lecture 2: A Modern Multi-Core Processor (Part I)*）
- **课程信息**：并行计算（Parallel Computing），Stanford CS149，Fall 2025。
- **右侧图示（今日座位图 / Today's Seating Chart）**：Kayvon 教授在教室座位分布图上做了一个流行文化彩蛋——红框圈出左半区并特意把左上角的“Kayvon 的讲台（Kayvon's Podium）”一并划入 **Team Conrad** 阵营；蓝框圈出右半区作为 **Team Jere** 阵营；而在讲台正前方居中的橙框区域则写着：“每个人都太令人难以忍受了，我只想专心学 CS149（Everyone is insufferable and I just want to study for CS149.）”。

---

### Slide 002 · 第 1 讲回顾：什么是计算机程序？

![Slide 002：第 1 讲回顾——什么是计算机程序？](/assets/slides/lec02/slide-002.jpg)

本页作为复习过渡页，回顾第 1 讲的第一个基础问题：**什么是计算机程序**（Review from class 1: What is a computer program?）。

---

### Slide 003 · 程序是一列处理器指令

![Slide 003：程序是一列处理器指令——C 语言代码编译为 x86-64 汇编指令序列](/assets/slides/lec02/slide-003.jpg)

**程序就是一列处理器指令**（A program is a list of processor instructions!）。程序员编写的高级语言源代码经过编译器编译（Compile code）后，会被翻译为底层处理器能够直接取指并顺序执行的机器指令列表。

左侧 C 语言源代码：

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

经编译后生成的右侧 x86-64 汇编指令序列（图中黄色高亮标出了 `for` 循环的终止条件比较与跳转 `cmpl`/`jge`，以及循环变量自增 `addl $1, %eax`；末行按原幻灯片原文保留为 `rets`）：

```asm
_main:
100000f10:  pushq  %rbp
100000f11:  movq   %rsp, %rbp
100000f14:  subq   $32, %rsp
100000f18:  movl   $0, -4(%rbp)
100000f1f:  movl   %edi, -8(%rbp)
100000f22:  movq   %rsi, -16(%rbp)
100000f26:  movl   $1, -20(%rbp)
100000f2d:  movl   $0, -24(%rbp)
100000f34:  cmpl   $10, -24(%rbp)       # 黄色高亮：判断 i < 10
100000f38:  jge    23 <_main+0x45>      # 黄色高亮：满足退出条件则跳出循环
100000f3e:  movl   -20(%rbp), %eax
100000f41:  addl   -20(%rbp), %eax
100000f44:  movl   %eax, -20(%rbp)
100000f47:  movl   -24(%rbp), %eax
100000f4a:  addl   $1, %eax             # 黄色高亮：循环计数 i++
100000f4d:  movl   %eax, -24(%rbp)
100000f50:  jmp    -33 <_main+0x24>
100000f55:  leaq   58(%rip), %rdi
100000f5c:  movl   -20(%rbp), %esi
100000f5f:  movb   $0, %al
100000f61:  callq  14
100000f66:  xorl   %esi, %esi
100000f68:  movl   %eax, -28(%rbp)
100000f6b:  movl   %esi, %eax
100000f6d:  addq   $32, %rsp
100000f71:  popq   %rbp
100000f72:  rets
```

---

### Slide 004 · 第 1 讲回顾：处理器做什么？

![Slide 004：第 1 讲回顾——处理器做什么？（展示 Intel Core i9 CPU、Apple Silicon SoC 与 NVIDIA 数据中心 GPU）](/assets/slides/lec02/slide-004.jpg)

本页提出第二个回顾问题：**处理器做什么**（Review from class 1: What does a processor do?）。下方并列展示了三种极具代表性的现代处理器实物图：
- **左**：Intel Core i9 X-series 桌面/工作站多核 CPU；
- **中**：采用统一封装内存的 Apple Silicon 芯片（SoC）；
- **右**：NVIDIA 数据中心级 SXM 形态 GPU 模组。

---

### Slide 005 · 处理器执行指令：Kayvon 的极简处理器模型

![Slide 005：处理器执行指令——Kayvon 教授的极简处理器三大核心部件](/assets/slides/lec02/slide-005.jpg)

**处理器负责执行指令**（A processor executes instructions）。为了便于建立硬件直觉，本讲抽象出“**Kayvon 教授的极简处理器**”（Professor Kayvon's Very Simple Processor），其内部由三大核心模块构成：

- **取指/译码单元**（Fetch/Decode，橙色模块）：负责决定下一条要执行哪一条指令（Determine what instruction to run next）。
- **算术逻辑单元 / 执行单元**（ALU / Execution Unit，黄色模块）：负责执行指令所描述的具体运算操作，该操作可能会修改处理器寄存器中的值或计算机内存中的数据（performs the operation described by an instruction, which may modify values in the processor's registers or the computer's memory）。
- **执行上下文**（Execution Context，蓝灰色模块）：由一组寄存器构成，图中标出了 `Register 0 (R0)`、`Register 1 (R1)`、`Register 2 (R2)` 与 `Register 3 (R3)`。寄存器用于维持程序状态，存储作为运算输入与输出的变量值（maintain program state: store value of variables used as inputs and outputs to operations）。

---

### Slide 006 · 执行程序：每周期执行一条指令（初始态）

![Slide 006：极简处理器执行程序示意图（初始状态，尚未取指）](/assets/slides/lec02/slide-006.jpg)

在“我的极简处理器”上，硬件**每个时钟周期执行一条指令**（My very simple processor: executes one instruction per clock）。

左侧为包含取指/译码单元（`Fetch/Decode`）、执行单元（`Execution Unit (ALU)`）与执行上下文（`Execution Context`）的极简处理器；右侧展示了一段待执行的汇编指令流（此时尚未高亮任何指令）：

```asm
ld   r0, addr[r1]
mul  r1, r0, r0
mul  r1, r1, r0
...
st   addr[r2], r0
```

---

### Slide 007 · 执行程序：第 1 个时钟周期

![Slide 007：极简处理器步进执行——第 1 条加载指令 ld](/assets/slides/lec02/slide-007.jpg)

第 1 个时钟周期：橙色三角指示器指向第 1 条指令 `ld r0, addr[r1]` 并将其高亮，极简处理器从内存加载数据到寄存器 `r0`（每时钟周期执行一条指令）。

---

### Slide 008 · 执行程序：第 2 个时钟周期

![Slide 008：极简处理器步进执行——第 2 条指令 mul r1, r0, r0](/assets/slides/lec02/slide-008.jpg)

第 2 个时钟周期：橙色三角指示器顺序推进到第 2 条指令 `mul r1, r0, r0` 并高亮，ALU 计算 `r0 * r0` 并将结果写入 `r1`。

---

### Slide 009 · 执行程序：第 3 个时钟周期

![Slide 009：极简处理器步进执行——第 3 条指令 mul r1, r1, r0](/assets/slides/lec02/slide-009.jpg)

第 3 个时钟周期：橙色三角指示器继续推进到第 3 条指令 `mul r1, r1, r0` 并高亮，ALU 计算 `r1 * r0`（即 $x^3$）并写回 `r1`。这组连续帧直观演示了最基础的顺序单发射处理器逐周期推进指令流的过程。

---

### Slide 010 · 具备指令级并行（ILP）的程序与依赖图

![Slide 010：具备指令级并行的程序序列与指令依赖图](/assets/slides/lec02/slide-010.jpg)

**具备指令级并行的程序**（A program with instruction level parallelism）：许多程序在单条指令序列内部就天然存在互不依赖的指令。左侧给出了按程序计数器（`PC`）编号的指令序列及各步的“执行期数值”（`value during execution`），右侧则画出对应的**指令依赖图**（Instruction dependency graph）：

| PC | 指令（Instruction） | 执行期数值 | 图中直接前驱边 |
| :---: | :--- | :---: | :--- |
| `00` | `a = 2` | `2` | 无 |
| `01` | `b = 4` | `4` | 无 |
| `02` | `tmp2 = a + b` | `6` | `00 → 02`, `01 → 02` |
| `03` | `tmp3 = tmp2 + a` | `8` | `02 → 03`（`00 → 03` 已由 `00 → 02 → 03` 传递蕴含） |
| `04` | `tmp4 = b + b` | `8` | `01 → 04` |
| `05` | `tmp5 = b * b` | `16` | `01 → 05` |
| `06` | `tmp6 = tmp2 + tmp4` | `14` | `02 → 06`, `04 → 06` |
| `07` | `tmp7 = tmp5 + tmp6` | `30` | `05 → 07`, `06 → 07` |
| `08` | `if (tmp3 > 7)` | `true` | `03 → 08` |
| `09` | `  print tmp3` | `8` | `08 → 09` |
| `10` | `else print tmp7` | （未执行） | `08 → 10`, `07 → 10` |

从右侧 DAG 依赖图可见，程序并非必须严格串行执行：
- 第 1 层：`00` 与 `01` 无依赖，可同时执行；
- 第 2 层：一旦 `a`、`b` 就绪，`02`、`04`、`05` 三条指令互不依赖，可同时执行；
- 第 3 层：`03` 与 `06` 分别在各自前驱完成后亦可并行；
- 最终分支判断 `08` 控制程序执行 `09` 还是 `10`。

---

### Slide 011 · 超标量处理器（Superscalar Processor）

![Slide 011：双发射超标量处理器结构与“遵守程序顺序”思考题](/assets/slides/lec02/slide-011.jpg)

**超标量处理器**（Superscalar processor）：为了挖掘单条指令流内部的指令级并行，硬件在单个核心中放置了两套取指/译码单元（`Fetch/Decode 1`、`Fetch/Decode 2`）、两个执行单元（`Exec 1`、`Exec 2`）以及顶部的**乱序控制逻辑**（`Out-of-order control logic`），共享同一份执行上下文（`Execution Context`）。图中所示处理器每个时钟周期最多可译码并执行两条指令（This processor can decode and execute up to two instructions per clock）。

- **超标量执行**（Superscalar execution）：处理器硬件在运行时**自动**从单条指令序列中寻找彼此独立的指令，并将它们并行调度到多个执行单元上同时执行。
- **思考题**：对于一台超标量处理器而言，“遵守程序顺序”（respect program order）究竟意味着什么？（What does it mean for a superscalar processor to "respect program order"?）
  - **深度解析**：尽管硬件可以在底层乱序、并发地执行无数据依赖的指令，但最终对软件可见的体系结构状态（寄存器提交结果、内存写入效果、控制流跳转以及精确异常行为）必须与严格按照程序源码顺序逐条执行的结果完全一致。

---

## 二、内存地址空间、访问延迟、缓存局部性与数据搬运能耗（Slides 012–025）

### Slide 012 · 第 1 讲回顾：什么是内存？

![Slide 012：第 1 讲回顾——什么是内存？（处理器与内存双向连接示意）](/assets/slides/lec02/slide-012.jpg)

本页过渡到内存子系统复习，提出第三个基础回顾问题：**什么是内存**（Review from class 1: What is memory?）。图示中左侧为处理器，右侧为**内存**（Memory），二者之间以双向箭头相连，表示处理器既从内存读取数据，也向内存写回结果。

---

### Slide 013 · 程序的内存地址空间

![Slide 013：程序的内存地址空间——按字节编址的 32 字节内存数组示例](/assets/slides/lec02/slide-013.jpg)

**程序的内存地址空间**（A program's memory address space）：
- 计算机的内存被组织为一个**字节数组**（an array of bytes）。
- 数组中的每一个字节都由其在内存中的“**地址**”（address，即数组下标位置）唯一标识（本课程统一假定内存按字节编址，byte-addressable）。
- 图中红色强调的两个读取示例：
  - “存储在地址 `0x8` 处的字节值为 `32`。”（The byte stored at address `0x8` has the value `32`.）
  - “存储在地址 `0x10`（十进制 `16`）处的字节值为 `128`。”（The byte stored at address `0x10` (16) has the value `128`.）
- 右侧示意图展示了总容量为 **32 字节** 的程序地址空间（合法地址范围从 `0x0` 到 `0x1F`）：

| 地址 | `0x0` | `0x1` | `0x2` | `0x3` | `0x4` | `0x5` | `0x6` | `0x7` | `0x8` | `0x9` | `0xA` | `0xB` | `0xC` | `0xD` | `0xE` | `0xF` | `0x10` | `...` | `0x1F` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **字节值** | `16` | `255` | `14` | `0` | `0` | `0` | `6` | `0` | **`32`** | `48` | `255` | `255` | `255` | `0` | `0` | `0` | **`128`** | `...` | `0` |

---

### Slide 014 · Load 指令：访问内存中的内容

![Slide 014：Load 加载指令——从寄存器 R2 指向的内存地址读取 4 字节写入 R0](/assets/slides/lec02/slide-014.jpg)

**加载指令**（Load: an instruction for accessing the contents of memory）：以极简处理器上的加载指令为例：

```asm
ld R0 <- mem[R2]
```

- **指令语义**：“请从寄存器 `R2` 所保存的地址开始，读取内存中连续 4 个字节的值，并将该值放入寄存器 `R0`。”（Please load the four-byte value in memory starting from the address stored by register R2 and put this value into register R0.）
- **图示状态**：
  - 处理器执行上下文中的寄存器当前值为：`R0: 96`、`R1: 64`、`R2: 0xff681080`（红色高亮）、`R3: 0x80486412`。
  - 右侧内存内容显示：`0xff68107c: 1024`、`0xff681080: 42`（红色高亮）、`0xff681084: 32`、`0xff681088: 0`。
  - 指令执行完成后，地址 `0xff681080` 处存放的 4 字节整数 `42` 将被加载并覆盖到寄存器 `R0` 中。

---

### Slide 015 · 术语定义：内存访问延迟

![Slide 015：内存访问延迟（Memory access latency）概念示意](/assets/slides/lec02/slide-015.jpg)

**核心术语**（Terminology）：
- **内存访问延迟**（Memory access latency）：
  - 指内存系统向处理器返回所请求数据需要耗费的时间（The amount of time it takes the memory system to provide data to the processor）。
  - 典型量级示例：约 100 个时钟周期，或约 100 纳秒（100 clock cycles, 100 nsec）。
- **下方动画示意图**：处理器向右侧的内存（Memory）发出一条数据请求（`Data request`），灰白渐变长条直观类比请求穿越漫长通道等待数据返回的过程（图中演示动画里夸大标示为 `Latency ~ 2 sec` 以方便课堂直观感受漫长的等待）。

---

### Slide 016 · 处理器停顿（Stalls）

![Slide 016：处理器停顿——访存延迟导致后续依赖指令被迫等待](/assets/slides/lec02/slide-016.jpg)

**停顿**（Stalls）：
- 当处理器无法执行指令流中的下一条指令——因为后续指令依赖于前一条尚未完成执行的指令——处理器就会发生“**停顿**”（stalls，即无法向前推进）。
- **访问内存是导致处理器停顿的主要根源**（Accessing memory is a major source of stalls）。考察如下指令序列：

```asm
ld  r0, mem[r2]
ld  r1, mem[r3]
add r0, r0, r1
```

- **数据依赖说明**：`add r0, r0, r1` 指令必须等到 `mem[r2]` 和 `mem[r3]` 的数据真正从内存加载完毕后才能执行（Dependency: cannot execute 'add' instruction until data from `mem[r2]` and `mem[r3]` have been loaded from memory）。
- 内存访问耗时通常高达数百个时钟周期（Memory access times ~ 100's of cycles），其中内存“访问时间”就是对延迟（latency）的直接度量。

---

### Slide 017 · 什么是缓存？（线性内存视图回顾）

![Slide 017：什么是缓存——先回顾处理器直接通过 load/store 访问线性字节数组的抽象视图](/assets/slides/lec02/slide-017.jpg)

本页作为缓存引入的第一步，先回顾程序员眼中的逻辑内存模型：
- 内存本质上就是一个线性的数值数组（Recall memory is just an array of values，右侧展示 `0x0` 至 `0x1F` 的字节数组）。
- 处理器提供 `load` 指令将数据从内存搬运到寄存器，并提供 `store` 指令将寄存器中的数据写回内存。

---

### Slide 018 · 什么是缓存？（片上数据缓存与缓存行）

![Slide 018：什么是缓存——片上 Data Cache 以缓存行为粒度保存 DRAM 子集副本](/assets/slides/lec02/slide-018.jpg)

**什么是缓存？内存抽象的底层硬件实现**（What are caches? Implementation of memory abstraction）：
- **红色重点结论**：**缓存是一项硬件实现细节，它不会影响程序的输出结果，只影响程序的运行性能**（A cache is a hardware implementation detail that does not impact the output of a program, only its performance）。
- 缓存是位于处理器芯片内部的片上存储（on-chip storage），用于保存主存中一部分数据的副本。
- 如果某个内存地址当前存储在“缓存中”，处理器对该地址执行 load/store 操作的速度会远快于数据仅存在于片外 DRAM 中的情况。
- **缓存以“缓存行”为粒度运作**（Caches operate at the granularity of "cache lines"）。如图所示的极简数据缓存（`Data Cache`）：
  - 总容量为 **2 个缓存行**（capacity of 2 lines）；
  - 每个缓存行容纳 **4 字节** 数据（each line holds 4 bytes of data）。
- **图示细节**：片上 `Data Cache` 当前缓存了来自右侧 `DRAM` 的两条 4 字节缓存行（图中红框与红箭头对应）：

| 缓存行起始地址（Line Address） | 缓存行内的 4 个字节值（Values in line） | 对应 DRAM 地址范围 |
| :---: | :---: | :---: |
| `0x4` | `0`, `0`, `6`, `0` | `0x4` – `0x7` |
| `0xC` | `255`, `0`, `0`, `0` | `0xC` – `0xF` |

---

### Slide 019 · 处理器如何决定把哪些数据留在缓存中？

![Slide 019：缓存组织与 LRU 最近最少使用替换策略](/assets/slides/lec02/slide-019.jpg)

**处理器如何决定在缓存中保留哪些数据？**（How does a processor decide what data to keep in cache?）
- 硬件电路级细节超出本课程重点范围，但建议同学们课后自行查阅以下体系结构术语：
  - **直接映射缓存**（Direct mapped cache）
  - **组相联缓存**（Set-associative cache）
  - **缓存行**（Cache line）
- 在现阶段建立心智模型时，只需假设：一个容量为 $N$ 字节的缓存会保存最近访问过的 $N$ 个地址对应的数据：
  - **LRU 替换策略**（Least Recently Used，最近最少使用）：当缓存已满、需要为新数据腾出空间时，驱逐缓存中最长时间未被访问的那份数据。

---

### Slide 020 · 缓存示例 1：空间局部性与时间局部性

![Slide 020：缓存示例 1——8 字节缓存（2 行 × 4 字节）下的冷未命中、命中与两种局部性](/assets/slides/lec02/slide-020.jpg)

**缓存示例 1**（Cache example 1）：
- **实验假设**：
  - 内存中存放一个 16 字节数组（`0x0`–`0xF`），自然划分为 4 条 4 字节缓存行：`Line 0x0`（红：`16, 255, 14, 0`）、`Line 0x4`（蓝：`0, 0, 6, 0`）、`Line 0x8`（绿：`32, 48, 255, 255`）、`Line 0xC`（紫：`255, 0, 0, 0`）；
  - 缓存总容量为 **8 字节**，每条缓存行 **4 字节**（因此缓存最多同时容纳 **2 条缓存行**）；
  - 采用 **LRU**（最近最少使用）替换策略。

按时间顺序（从上到下）追踪访存序列与缓存状态变化：

| 访问地址 | 缓存动作（Cache action） | 加载完成后的缓存状态（Cache state） | 局部性体现 |
| :---: | :--- | :--- | :--- |
| `0x0` | 冷未命中（"cold miss"），加载 `Line 0x0` | `[0x0]` | 首次访问 |
| `0x1` | 命中（hit） | `[0x0]` | 空间局部性 |
| `0x2` | 命中（hit） | `[0x0]` | 空间局部性 |
| `0x3` | 命中（hit） | `[0x0]` | 空间局部性 |
| `0x2` | 命中（hit） | `[0x0]` | 时间局部性 |
| `0x1` | 命中（hit） | `[0x0]` | 时间局部性 |
| `0x4` | 冷未命中（"cold miss"），加载 `Line 0x4` | `[0x0]`, `[0x4]` | 首次访问新行 |
| `0x1` | 命中（hit） | `[0x0]`, `[0x4]` | 时间局部性 |

右下角灰色总结框指出该访问序列中体现的两种“**数据局部性**”（data locality）：
- **空间局部性**（Spatial locality）：将整条缓存行加载进缓存，相当于为后续访问**同一缓存行内不同地址**提前“预加载”了数据，从而带来缓存命中。
- **时间局部性**（Temporal locality）：在较短时间内重复访问**同一个地址**，直接命中缓存。

---

### Slide 021 · 缓存示例 2：顺序扫描与容量未命中

![Slide 021：缓存示例 2——顺序遍历 16 字节数组再回读 0x0 触发 LRU 驱逐与容量未命中](/assets/slides/lec02/slide-021.jpg)

**缓存示例 2**（Cache example 2）：保持与上一页完全相同的缓存配置（总容量 8 字节，4 字节/行，共 2 行，LRU 替换策略），但程序顺序扫描整个 16 字节数组（`0x0` 至 `0xF`），随后再次读取 `0x0`：

| 访问地址 | 缓存动作（Cache action） | 加载完成后的缓存状态（Cache state） |
| :---: | :--- | :--- |
| `0x0` | 冷未命中（"cold miss"），加载 `0x0` | `[0x0]` |
| `0x1` – `0x3` | 连续 3 次命中（hit） | `[0x0]` |
| `0x4` | 冷未命中（"cold miss"），加载 `0x4` | `[0x0]`, `[0x4]` |
| `0x5` – `0x7` | 连续 3 次命中（hit） | `[0x0]`, `[0x4]` |
| `0x8` | 冷未命中（"cold miss"），加载 `0x8`（**驱逐 `0x0`**） | `[0x8]`, `[0x4]` |
| `0x9` – `0xB` | 连续 3 次命中（hit） | `[0x8]`, `[0x4]` |
| `0xC` | 冷未命中（"cold miss"），加载 `0xC`（**驱逐 `0x4`**） | `[0x8]`, `[0xC]` |
| `0xD` – `0xF` | 连续 3 次命中（hit） | `[0x8]`, `[0xC]` |
| `0x0` | **容量未命中**（"capacity miss"），加载 `0x0`（**驱逐 `0x8`**） | `[0x0]`, `[0xC]` |

可以看到，因为工作集大小（16 字节，4 行）大于缓存总容量（8 字节，2 行），当程序读到数组末尾时，开头加载过的 `Line 0x0` 早已被 LRU 策略驱逐，导致再次访问 `0x0` 时触发**容量未命中**（capacity miss）。

---

### Slide 022 · 缓存缩短停顿时间（降低访存延迟）

![Slide 022：缓存通过降低访存延迟缩短处理器停顿](/assets/slides/lec02/slide-022.jpg)

**缓存缩短停顿长度（降低内存访问延迟）**（Caches reduce length of stalls (reduce memory access latency)）：
- 当处理器访问的数据常驻于缓存中时，处理器能够高效运转（Processors run efficiently when they access data that is resident in caches）。
- 当处理器访问其**最近访问过的数据**时，缓存能够显著降低内存访问延迟！（Caches reduce memory access latency when processors accesses data that they have recently accessed! \*）
- **脚注（\*）**：除了降低延迟之外，**缓存还能提供极高的数据传输带宽**（Caches also provide high bandwidth data transfer）。

---

### Slide 023 · 现代计算机中线性地址空间背后的多级缓存层次

![Slide 023：现代处理器多级缓存层次结构（L1 32KB、L2 256KB、L3 20MB 与 DRAM 64GB）](/assets/slides/lec02/slide-023.jpg)

**现代计算机对线性内存地址空间抽象的底层实现相当复杂**（The implementation of the linear memory address space abstraction on a modern computer is complex）：

- 顶部红色标注指出：一条看似简单的指令“将地址 `X` 处存储的值加载到寄存器 `R0`”，背后可能触发跨越多个数据缓存层级乃至片外 DRAM 的一整套复杂硬件操作序列。
- **常见硬件组织方式：多级缓存层次结构**（hierarchy of caches）——包括 **一级缓存**（Level 1, L1）、**二级缓存**（Level 2, L2）和 **三级缓存**（Level 3, L3）：
  - **离处理器越近、容量越小的缓存 $\rightarrow$ 延迟越低**（Smaller capacity caches near processor $\rightarrow$ lower latency）；
  - **离处理器越远、容量越大的缓存 $\rightarrow$ 延迟越高**（Larger capacity caches farther away $\rightarrow$ larger latency）。
- **图示典型规模**：处理器核心内含 `L1 cache (32 KB)` 与 `L2 cache (256 KB)`，片上外侧连接大容量 `L3 cache (20 MB)`，再经双向总线访问片外 `DRAM (64 GB)`。

---

### Slide 024 · 各级存储的数据访问延迟对比（Kaby Lake CPU）

![Slide 024：Intel Kaby Lake CPU（4 GHz）各级缓存与 DRAM 访问延迟周期对比](/assets/slides/lec02/slide-024.jpg)

**数据访问耗时**（Data access times，以 4 GHz 主频的 Intel Kaby Lake CPU 为基准，单位为时钟周期数）：

| 数据所在位置 | 访问延迟（4 GHz 下的时钟周期数） | 换算时间（约值） |
| :--- | :---: | :---: |
| 位于 **L1 缓存**（Data in L1 cache） | **4** 周期 | ~1 ns |
| 位于 **L2 缓存**（Data in L2 cache） | **12** 周期 | ~3 ns |
| 位于 **L3 缓存**（Data in L3 cache） | **38** 周期 | ~9.5 ns |
| 位于 **DRAM** 最佳情况（Data in DRAM, best case） | **~248** 周期 | ~62 ns |

从 L1 缓存到片外 DRAM，延迟相差超过 **60 倍**，这直观解释了为何缓存命中率对性能具有决定性影响。

---

### Slide 025 · 数据搬运的高昂能耗代价

![Slide 025：数据搬运与算术运算的能耗数量级对比（Bill Dally 与 Tom Olson 数据）](/assets/slides/lec02/slide-025.jpg)

**数据搬运具有极高的能耗代价**（Data movement has high energy cost）：
- **现代系统设计的黄金经验法则**：始终设法减少计算机内部的数据搬运量（always seek to reduce amount of data movement in a computer）。
- **数量级估算数据**（"Ballpark" numbers）：

| 操作类型 | 单次能耗估算 | 备注 |
| :--- | :---: | :--- |
| 整数运算（Integer op） | ~1 pJ \* | 极低 |
| 浮点运算（Floating point op） | ~20 pJ \* | 约为整数运算的 20 倍 |
| 从片上 1 mm 处小型局部 SRAM 读取 64 bit | ~26 pJ | 与单次浮点运算同量级 |
| 从低功耗移动 DRAM（LPDDR）读取 64 bit | **~1200 pJ** | 约为浮点运算的 60 倍、整数运算的 1200 倍 |

- **系统级推论**（Implications）：
  - 以 10 GB/sec 的速率从内存读取数据，仅访存本身就会消耗约 **1.6 瓦**（1.6 watts）的功耗；
  - 而一颗移动端 GPU 的**全部功耗预算**总共才约 **1 瓦**（别忘了手机同时还在运行 CPU、屏幕、基带射频等模块）；
  - 一部 iPhone 6 的电池总能量约为 **7 瓦时**（7 watt-hours；作为对比，Kayvon 的 MacBook Pro 笔记本电池为 99 瓦时）；
  - **结论**：**充分利用局部性至关重要！！！**（Exploiting locality matters!!!）
- **脚注（\*）**：上述算术能耗仅指执行逻辑运算本身的开销，尚未计入指令译码、从寄存器读取操作数等额外开销。
- **数据来源**：Bill Dally（NVIDIA）、Tom Olson（ARM）。

---

## 三、课程主线与示例程序：从单核超标量迈向多核并行（Slides 026–042）

### Slide 026 · 今日课程路线图

![Slide 026：今日主题——从软件工程师视角理解现代并行处理器高吞吐的三大核心概念](/assets/slides/lec02/slide-026.jpg)

**今日内容**（Today）：
- 今天我们讨论计算机体系结构……**从软件工程师的视角出发**（from a software engineer's perspective）。
- 现代并行处理器实现高吞吐量所依赖的三大核心概念：
  - 其中**两个聚焦于并行执行**：**多核**（multi-core）与 **SIMD 并行执行**（SIMD parallel execution）；
  - **一个聚焦于应对内存延迟挑战**：**硬件多线程**（multi-threading）。
- 理解这些基础知识将帮助你：
  - 理解并优化自己编写的并行程序的性能；
  - 对“哪些工作负载能从高速并行机器中真正受益”建立起敏锐的工程直觉。

---

### Slide 027 · 今日示例程序：泰勒展开计算数组正弦 `sinx`

![Slide 027：今日示例程序 sinx——用泰勒级数对 N 个浮点数逐元素计算 sin(x)](/assets/slides/lec02/slide-027.jpg)

**今日示例程序**（Today's example program）：使用泰勒级数展开公式，对包含 $N$ 个浮点数的输入数组 `x[0..N-1]` 逐元素计算 $\sin(x)$ 并写入输出数组 `y[0..N-1]`：

$$\sin(x) = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \frac{x^7}{7!} + \cdots$$

```c
void sinx(int N, int terms, float* x, float* y)
{
  for (int i=0; i<N; i++)
  {
    float value = x[i];
    float numer = x[i] * x[i] * x[i];
    int denom = 6; // 3!
    int sign = -1;

    for (int j=1; j<=terms; j++)
    {
      value += sign * numer / denom;
      numer *= x[i] * x[i];
      denom *= (2*j+2) * (2*j+3);
      sign *= -1;
    }

    y[i] = value;
  }
}
```

右侧示意图展示了输入数组 `x[0], x[1], ..., x[N-2], x[N-1]` 与输出数组 `y[0], y[1], ..., y[N-2], y[N-1]` 之间的一一对应关系：每个输出元素 `y[i]` 仅依赖于对应的输入元素 `x[i]`。

---

### Slide 028 · 编译示例程序：生成标量指令流

![Slide 028：编译器将 sinx C 代码编译为逐元素处理的标量指令流](/assets/slides/lec02/slide-028.jpg)

**编译程序**（Compile program）：将左侧 C 语言编写的 `sinx` 送入编译器（`compiler`），得到右侧的**已编译指令流（标量指令）**（Compiled instruction stream (scalar instructions)）。每一轮外层循环读取一个标量输入 `x[i]`，顺序执行一系列标量指令，最终写出一个标量输出 `y[i]`：

```asm
ld   r0, addr[r1]
mul  r1, r0, r0
mul  r1, r1, r0
...
st   addr[r2], r0
```

---

### Slide 029 · 在极简处理器上执行 `sinx`

![Slide 029：极简处理器每周期顺序执行一条标量指令逐元素计算 sinx](/assets/slides/lec02/slide-029.jpg)

**执行程序**（Execute program）：将该标量指令流放到“我的极简处理器”上执行——处理器每时钟周期仅执行一条指令（executes one instruction per clock），逐个元素完成从 `x[i]` 到 `y[i]` 的计算。

---

### Slide 030 · 超标量处理器的局限：依赖链中缺乏 ILP

![Slide 030：双发射超标量处理器在 sinx 开头存在紧密数据依赖，区域内无 ILP 可挖掘](/assets/slides/lec02/slide-030.jpg)

**超标量处理器**（Superscalar processor）：图示双发射超标量处理器拥有两套 `Fetch/Decode`、两个 `Exec` 执行单元以及顶部的乱序控制逻辑，**前提是指令流中确实存在互不依赖的指令**，它才能每周期译码并执行两条指令。

然而，图中红圈框出了 `sinx` 指令流开头的三条连续指令：

```asm
ld   r0, addr[r1]   # 加载 x[i] 到 r0
mul  r1, r0, r0     # 依赖 r0，计算 x[i]^2
mul  r1, r1, r0     # 依赖 r1，计算 x[i]^3
```

**底部重要注释**：**程序的这一区域内不存在任何指令级并行（ILP）**（Note: No ILP exists in this region of the program）。由于每条指令都紧接着依赖上一条指令的结果，即便处理器具备双发射乱序硬件，在此处也无法同时让两个执行单元忙起来。

---

### Slide 031 · 多核时代之前的处理器设计哲学

![Slide 031：前多核时代处理器——绝大多数芯片晶体管都用于加速单条指令流](/assets/slides/lec02/slide-031.jpg)

**前多核时代的处理器**（Pre multi-core era processor）：
- **核心特征**：芯片上**绝大多数晶体管**都被用来执行那些旨在让**单条**指令流（a *single* instruction stream）跑得更快的复杂逻辑。
- **图示微架构布局**：左侧仅有两套 `Fetch/Decode`、两个 `Exec Unit (ALU)` 和一个 `Execution Context`；而右侧占据大片硅片面积的都是辅助单线程加速的“重型装备”：
  - 超大的数据缓存（`Data cache (a big one)`）；
  - 复杂的乱序执行控制逻辑（`Out-of-order control logic`）；
  - 花哨精密的分支预测器（`Fancy branch predictor`）；
  - 硬件内存预取器（`Memory pre-fetcher`）。
- **旧时代晶体管增长公式**：更多晶体管 = 更大的缓存 + 更聪明的乱序逻辑 + 更聪明的分支预测器等（More transistors = larger cache, smarter out-of-order logic, smarter branch predictor, etc.）。但这条路逐渐面临功耗墙与收益递减的瓶颈。

---

### Slide 032 · 多核时代的处理器与核心思想一

![Slide 032：多核时代处理器——核心思想 #1：用增长的晶体管预算增加更多核心](/assets/slides/lec02/slide-032.jpg)

**多核时代的处理器**（Multi-core era processor）引出了本讲的**核心思想 #1**（Idea #1）：
- 与其继续把新增晶体管投入到越来越复杂的硬件逻辑中去勉强加速单条指令流（例如更深更复杂的乱序执行与推测执行逻辑）；
- 不如利用持续增长的晶体管数量，在芯片上**增加更多处理器核心**（Use increasing transistor count to add more cores to the processor）。

左侧图示回归精简高效的单核基本结构（`Fetch/Decode` + `Exec Unit (ALU)` + `Execution Context`），作为复制多核的基本构建单元。

---

### Slide 033 · 双核处理器：并行计算两个元素

![Slide 033：双核处理器并行执行两条指令流，以更简核心换取 2 × 0.75 = 1.5 倍潜在加速](/assets/slides/lec02/slide-033.jpg)

**双核：并行计算两个元素**（Two cores: compute two elements in parallel）：
- 芯片上放置两个相对简单的核心，左核运行处理元素 `x[i]` 的指令流，右核同时运行处理元素 `x[j]` 的指令流（注：原图两核底部输出框文字沿用了 `x[i]`/`x[j]`，语义对应写回结果 `y[i]`/`y[j]`）。
- **性能权衡算账**：
  - **更简单的核心**（Simpler cores）：单个核心在执行单条指令流时，可能比原来那个复杂“花哨”的大核更慢（例如慢 25%，单核性能仅剩原来的 $0.75\times$）。
  - **但现在拥有两个核心**：如果能同时用满双核，总吞吐潜能达到：

$$2 \times 0.75 = 1.5\text{（具备实现加速的潜力！）}$$

---

### Slide 034 · 现实困境：串行 C 程序并未表达任何并行性

![Slide 034：未表达并行性的串行 C 程序在更简双核上反而变慢 25%](/assets/slides/lec02/slide-034.jpg)

**但是，我们原来的程序并没有表达任何并行性**（But our program expresses no parallelism）：

```c
void sinx(int N, int terms, float* x, float* y)
{
  for (int i=0; i<N; i++)
  {
    float value = x[i];
    float numer = x[i] * x[i] * x[i];
    int denom = 6; // 3!
    int sign = -1;
    for (int j=1; j<=terms; j++)
    {
      value += sign * numer / denom;
      numer *= x[i] * x[i];
      denom *= (2*j+2) * (2*j+3);
      sign *= -1;
    }
    y[i] = value;
  }
}
```

- **警示说明**（红色感叹号标示）：这段标准 C 程序会被编译为**单条指令流**，仅作为**一个线程**运行在**一个处理器核心**上。
- 如果多核芯片中每个更简单的核心比原来的复杂单核慢 25%，那么这段未做并行化改造的程序不仅没有变快，反而会**比以前慢 25%**！

---

### Slide 035 · 示例：使用 C++ 线程显式表达并行性

![Slide 035：使用 C++ std::thread 将数组一分为二在两个线程上并行执行 sinx](/assets/slides/lec02/slide-035.jpg)

**示例：使用 C++ 线程表达并行性**（Example: expressing parallelism using C++ threads）：程序员可以手动利用 `std::thread` 创建工作线程，将长度为 `N` 的数组切分为前后两半——子线程计算前 `N/2` 个元素，主线程同时计算剩余的 `N - N/2` 个元素，最后调用 `join()` 汇合等待完成：

```cpp
typedef struct {
  int N;
  int terms;
  float* x;
  float* y;
} my_args;

void my_thread_func(my_args* args)
{
  sinx(args->N, args->terms, args->x, args->y); // 子线程执行计算工作
}

void parallel_sinx(int N, int terms, float* x, float* y)
{
  std::thread my_thread;
  my_args args;
  args.N = N/2;
  args.terms = terms;
  args.x = x;
  args.y = y;

  my_thread = std::thread(my_thread_func, &args);    // 启动新线程
  sinx(N - args.N, terms, x + args.N, y + args.N);   // 主线程同步处理后半段
  my_thread.join();                                  // 等待子线程执行结束
}
```

（右侧同时保留了原标量 `sinx` 函数供两个线程共同调用。）

---

### Slide 036 · 数据并行表达：虚构语言中的 `forall` 语法

![Slide 036：使用虚构语言中的 forall 关键字向编译器声明各次循环迭代相互独立](/assets/slides/lec02/slide-036.jpg)

**数据并行表达**（Data-parallel expression，采用 Kayvon 教授虚构编程语言中的 `forall` 构造）：

```c
void sinx(int N, int terms, float* x, float* y)
{
  // declares that loop iterations are independent
  forall (int i from 0 to N)
  {
    float value = x[i];
    float numer = x[i] * x[i] * x[i];
    int denom = 6; // 3!
    int sign = -1;
    for (int j=1; j<=terms; j++)
    {
      value += sign * numer / denom;
      numer *= x[i] * x[i];
      denom *= (2*j+2) * (2*j+3);
      sign *= -1;
    }
    y[i] = value;
  }
}
```

- 在这段代码中，程序员通过 `forall` 明确向编译器声明：**循环的各个迭代之间完全独立、互不干扰**。
- 拥有了这一高层语义信息后，你可以想象编译器就能自动为你生成多线程并行代码，而无需程序员手动编写繁琐的线程启动、参数打包与同步样板代码。

---

### Slide 037 · 四核处理器：同时并行计算四个元素

![Slide 037：四核处理器同时运行四条独立指令流并行计算四个元素](/assets/slides/lec02/slide-037.jpg)

**四核：并行计算四个元素**（Four cores: compute four elements in parallel）：将双核思路进一步扩展到 4 个核心——芯片内集成 4 套完整的核心（每核自带独立的 `Fetch/Decode`、`Exec (ALU)` 与 `Execution Context`），左侧 4 条独立的指令流同时处理 4 个数组元素。

---

### Slide 038 · 十六核处理器：同时并行计算十六个元素

![Slide 038：十六核处理器阵列（4×4）同时执行十六条指令流](/assets/slides/lec02/slide-038.jpg)

**十六核：并行计算十六个元素**（Sixteen cores: compute sixteen elements in parallel）：芯片阵列进一步扩展为 $4 \times 4 = 16$ 个核心，对应左侧 16 条彼此独立的指令流同时推进。

- **底部总结**：**16 个核心，16 条同时执行的指令流**（Sixteen cores, sixteen simultaneous instruction streams）。

---

### Slide 039 · 真实案例：Intel “Comet Lake” 10 核桌面 CPU

![Slide 039：Intel 第 10 代 Comet Lake Core i9 10 核 CPU（2020）芯片裸片显微图](/assets/slides/lec02/slide-039.jpg)

**真实多核 CPU 实例**（Example: multi-core CPU）：**Intel “Comet Lake” 第 10 代 Core i9 10 核 CPU**（2020）芯片裸片（die shot）标注图。
- 白框清晰标出了排列成上下两排、每排 5 个的 10 个同构处理器核心（`Core 1` 至 `Core 5` 位于上排，`Core 6` 至 `Core 10` 位于下排），中间穿插共享 L3 缓存与环形互连，右侧大块区域为集成显卡等非核模块。

---

### Slide 040 · 真实案例：NVIDIA GeForce RTX 4090 多核 GPU

![Slide 040：NVIDIA GeForce RTX 4090（2022）芯片裸片图——144 个 SM 处理块](/assets/slides/lec02/slide-040.jpg)

**多核 GPU 实例**（Multi-core GPU）：**GeForce RTX 4090**（2022）芯片裸片显微图。
- 整颗 Ada Lovelace 完整裸片上密密麻麻地集成了高达 **144 个处理块（称为 SM，Streaming Multiprocessor）**（左下角白色方框示例性圈出了其中一列 6 个 SM）。与 CPU 的 10 个大核相比，GPU 将多核扩展理念推向极致，用极大量精简的高吞吐核心铺满芯片面积。

---

### Slide 041 · 异构多核案例：Apple A15 Bionic 移动芯片

![Slide 041：Apple A15 Bionic 芯片裸片标注图——2 个大核 + 4 个小核及 GPU/NPU 模块](/assets/slides/lec02/slide-041.jpg)

**Apple A15 Bionic**（图片来源：TechInsights Inc.）：现代多核芯片并不要求所有核心完全相同，而是广泛采用**大小核异构设计**（Two "big cores" + four "small" cores）：
- **2 个“大”CPU 核心**（红箭头指向底部 `CPU 1` 区域，配备专用 `CPU 1 cache` 与 `CPU 1 SL`）：追求极致的单线程峰值性能；
- **4 个“小”CPU 核心**（红箭头指向中部 `CPU 2` 区域，配备 `CPU 2 cache` 与 `CPU 2 SL`）：占地面积显著更小，主打高能效与后台并发任务；
- 此外裸片上还清晰可见顶部的 5 核 `GPU`、中部两块大容量 `L3 cache` 以及底部的多单元 `NPU` 神经网络加速器。

---

### Slide 042 · 异构多核案例：Apple M1 桌面/笔记本芯片

![Slide 042：Apple M1 芯片裸片标注图——4 个 Firestorm 性能大核 + 4 个 Icestorm 能效小核](/assets/slides/lec02/slide-042.jpg)

**Apple M1 Silicon（同样采用异构核心设计）**（Apple M1 Silicon (also heterogenous cores)，图片来源：Anandtech）：
- **4 个“大”性能核心 + 4 个“小”能效核心 \***（Four "big cores" + four "small" CPU cores \*）：
  - 红箭头分别指向左侧的 **4 个 Firestorm 性能大核**（`4 Firestorm Perf Cores + 12MB L2`）与右下角的 **4 个 Icestorm 能效小核**（`4 Icestorm Efficiency Cores + 4MB L2`），从硅片面积可以直观看出“大核”与“小核”的晶体管投入差距；
- **脚注（\*）**：**这甚至还没有计入片上的 GPU 核心或神经网络加速硬件**（\* not even counting the GPU cores or the neural acceleration hardware——裸片中还清楚标注了顶部的 `8-Core GPU`、底部的 `16-Core Neural Engine`、中部 `SLC Cache` 以及右侧 `8x 16b LPDDR4X Channels`）。

---

## 四、核心思想二：SIMD 向量执行、分支发散与显式/隐式向量化（Slides 043–061）

### Slide 043 · 再看数据并行表达：不同数据执行完全相同的指令序列

![Slide 043：数据并行程序的另一核心性质——所有循环迭代在不同输入元素上执行完全相同的指令序列](/assets/slides/lec02/slide-043.jpg)

**数据并行表达**（Data-parallel expression，同样以 Kayvon 的虚构语言 `forall` 为例，这里输出数组命名为 `result`）：

```c
void sinx(int N, int terms, float* x, float* result)
{
  // declares that loop iterations are independent
  forall (int i from 0 to N)
  {
    float value = x[i];
    float numer = x[i] * x[i] * x[i];
    int denom = 6; // 3!
    int sign = -1;
    for (int j=1; j<=terms; j++)
    {
      value += sign * numer / denom;
      numer *= x[i] * x[i];
      denom *= (2*j+2) * (2*j+3);
      sign *= -1;
    }
    result[i] = value;
  }
}
```

右侧揭示了这段代码的另一项极为关键的性质：
- 并行性存在于循环的各个迭代之间（Parallelism is across iterations of the loop）；
- **所有循环迭代执行的都是完全相同的指令序列**（由循环体所定义），仅仅是作用在由 `x[i]` 给出的**不同输入数据**上（循环体统一计算 $\sin(x[i])$）。

既然大家做的动作一模一样，为什么还要为每个元素都配一套昂贵的取指与译码逻辑呢？这自然引出了本讲的第二个核心架构思想。

---

### Slide 044 · 核心思想二：增加 ALU 实现 SIMD 处理

![Slide 044：核心思想 #2——在单核内配置 8 个共享同一取指/译码单元的 ALU，实现 SIMD 并行](/assets/slides/lec02/slide-044.jpg)

**增加执行单元（ALU）以提升计算能力**（Add execution units (ALUs) to increase compute capability）——引出**核心思想 #2**（Idea #2）：
- **将管理一条指令流的硬件成本与复杂度分摊到多个 ALU 之上**（Amortize cost/complexity of managing an instruction stream across many ALUs）。
- **SIMD 处理**（SIMD processing：**Single Instruction, Multiple Data**，单指令多数据）：
  - **同一条指令被广播给所有 ALU**（图中顶部仅保留一个 `Fetch/Decode` 单元，下方排列 `ALU 0` 至 `ALU 7` 共 8 个执行单元，底部的 `Execution Context` 扩展为可存放宽向量数据的向量寄存器组）；
  - **该操作在所有 ALU 上并行执行**（This operation is executed in parallel on all ALUs）。

---

### Slide 045 · 回顾原始标量程序与标量指令流

![Slide 045：回顾原始标量版 sinx 程序——每次循环用标量指令处理 1 个 32 位浮点数](/assets/slides/lec02/slide-045.jpg)

**回顾我们最初的标量程序**（Recall our original scalar program）：左侧为标量版 `sinx` C 代码，右侧为其编译得到的标量汇编指令流（`ld r0, addr[r1]`、`mul r1, r0, r0`、`mul r1, r1, r0`、……、`st addr[r2], r0`）：
- 原始编译后的程序使用**标量指令**（scalar instructions）操作**标量寄存器**（例如 32 位 `float`），每次迭代仅处理 **1 个数组元素**（从 `x[i]` 到 `y[i]`）。

---

### Slide 046 · 使用 AVX 内建函数编写向量程序

![Slide 046：使用 Intel AVX 内建数据类型 __m256 与函数编写 8 宽向量版 sinx](/assets/slides/lec02/slide-046.jpg)

**向量程序（使用 AVX 内建函数）**（Vector program (using AVX intrinsics)）：C 程序员可以通过 `<immintrin.h>` 提供的**内建数据类型与内建函数**（Intrinsic datatypes and functions），直接对包含 **8 个 32 位数值的向量**（例如 8 个 `float` 组成的 256 位向量 `__m256`）进行编程：

```c
#include <immintrin.h>

void sinx(int N, int terms, float* x, float* y)
{
  float three_fact = 6; // 3!
  for (int i=0; i<N; i+=8)
  {
    __m256 origx = _mm256_load_ps(&x[i]);
    __m256 value = origx;
    __m256 numer = _mm256_mul_ps(origx, _mm256_mul_ps(origx, origx));
    __m256 denom = _mm256_broadcast_ss(&three_fact);
    int sign = -1;

    for (int j=1; j<=terms; j++)
    {
      // value += sign * numer / denom
      __m256 tmp = _mm256_div_ps(_mm256_mul_ps(_mm256_set1ps(sign), numer), denom);
      value = _mm256_add_ps(value, tmp);

      numer = _mm256_mul_ps(numer, _mm256_mul_ps(origx, origx));
      denom = _mm256_mul_ps(denom, _mm256_broadcast_ss((2*j+2) * (2*j+3)));
      sign *= -1;
    }
    _mm256_store_ps(&y[i], value);
  }
}
```

- **代码要点与勘误注记**：
  - 外层循环步长变为 `i += 8`，每次迭代用 `_mm256_load_ps(&x[i])` 一次性加载 8 个连续浮点数，最终用 `_mm256_store_ps(&y[i], value)` 写回 8 个结果。
  - 注：上述代码忠实还原了原幻灯片写法；在实际 C/AVX2 编译中，`_mm256_set1ps` 的标准名称为 `_mm256_set1_ps`，而 `_mm256_broadcast_ss` 的参数应为指向 `float` 的指针（或改用 `_mm256_set1_ps((float)((2*j+2) * (2*j+3)))`）。

---

### Slide 047 · 向量程序的编译结果：256 位向量指令流

![Slide 047：AVX 向量程序编译为 256 位向量指令，同时处理 8 个连续数组元素](/assets/slides/lec02/slide-047.jpg)

**向量程序（使用 AVX 内建函数）的编译结果**：与 Slide 045 形成鲜明对照，左侧粉色框高亮了 `i += 8` 的步进循环，右侧展示了编译后生成的向量指令流：

```asm
vloadps   xmm0, addr[r1]
vmulps    xmm1, xmm0, xmm0
vmulps    xmm1, xmm1, xmm0
...
vstoreps  addr[xmm2], xmm0
```

- **已编译程序说明**：使用**向量指令**在 **256 位向量寄存器**上**同时处理 8 个数组元素**（从 `x[i:i+8]` 的 8 个输入格流经向量指令，生成 `y[i:i+8]` 的 8 个输出格）。
- 注：原幻灯片以教学伪汇编形式写为 `vloadps`/`vstoreps` 与 `xmm0`–`xmm2`；在真实 x86 AVX/AVX2 ISA 中，256 位向量寄存器命名为 `ymm0`–`ymm15`，对应加载/存储指令为 `vmovaps`/`vmovups`。

---

### Slide 048 · 16 个 SIMD 核心：同时并行计算 128 个元素

![Slide 048：多核与 SIMD 叠加——16 核心 × 8 宽 SIMD = 128 个 ALU，同时处理 128 个元素](/assets/slides/lec02/slide-048.jpg)

**16 个 SIMD 核心：并行计算 128 个元素**（16 SIMD cores: 128 elements in parallel）：将“核心思想 #1（多核）”与“核心思想 #2（SIMD）”叠加组合，得到 $4 \times 4 = 16$ 个核心，且每个核心配备 8 个 SIMD ALU 与宽向量寄存器上下文：
- 左侧 16 条向量指令流各自同时吞吐 8 个数据元素；
- **底部总结**：**16 个核心、128 个 ALU、16 条同时执行的指令流**（16 cores, 128 ALUs, 16 simultaneous instruction streams）。

---

### Slide 049 · 回到 `forall`：高层数据并行抽象的双重威力

![Slide 049：高层 forall 数据并行表达可同时驱动编译器自动生成多核线程与核内 SIMD 向量指令](/assets/slides/lec02/slide-049.jpg)

**数据并行表达**（Data-parallel expression）：再次审视采用 `forall` 写法的 `sinx` 代码：
- 程序使用 `forall` 向编译器同时宣告了两件宝贵事实：
  1. 循环的各个迭代之间**相互独立**；
  2. **完全相同的循环体**将在大量数据元素上重复执行。
- 凭借这一高层抽象，编译器得以**同时自动生成两级并行代码**：既可以生成跨核并行的**多线程代码**（利用多核），也可以生成**向量指令**（利用单核内部的 SIMD 处理能力）。

---

### Slide 050 · 如果程序包含条件分支怎么办？（初始态）

![Slide 050：SIMD 条件执行问题引入——8 宽 ALU 执行含 if/else 的 forall 循环（进入分支前）](/assets/slides/lec02/slide-050.jpg)

**遇到条件执行怎么办？**（What about conditional execution?）

考虑下面这段带有 `if / else` 条件分支的 `forall` 代码（右侧灰框）：

```c
forall (int i from 0 to N) {
  float t = x[i];
  <unconditional code>

  if (t > 0.0) {
    t = t * t;
    t = t * 50.0;
    t = t + 100.0;
  } else {
    t = t + 30.0;
    t = t / 10.0;
  }

  <resume unconditional code>
  y[i] = t;
}
```

- 左侧时间轴 `Time (clocks)` 向下推进，上方横排着 `ALU 1` 至 `ALU 8` 共 8 个 SIMD 通道。
- 在执行分支之前的无条件代码（`float t = x[i];` 与 `<unconditional code>`）期间，8 个 ALU 满载同步推进，发挥 100% 吞吐。

---

### Slide 051 · 条件执行：评估条件谓词（T / F 掩码生成）

![Slide 051：8 个 SIMD 通道各自评估 t > 0.0，得到 T T F T F F F F 的分歧结果](/assets/slides/lec02/slide-051.jpg)

当 8 个通道同步推进到条件判断 `if (t > 0.0)` 时，每个 ALU 依据各自寄存器中不同的 `t` 值进行判定，产生了不同的真假结果：
- **判定为真**（`T`，黄色标注）：`ALU 1`、`ALU 2`、`ALU 4`（共 3 个通道需执行 `if` 分支）；
- **判定为假**（`F`，白色标注）：`ALU 3`、`ALU 5`、`ALU 6`、`ALU 7`、`ALU 8`（共 5 个通道需执行 `else` 分支）。

但单个 SIMD 核心只有一套取指/译码单元，每个时钟周期只能向全部 8 个 ALU 广播**同一条指令**——它无法在同一周期既执行 `if` 又执行 `else`！

---

### Slide 052 · 掩码屏蔽机制：串行执行两条分支与性能折损

![Slide 052：SIMD 掩码屏蔽执行——先执行 if 分支屏蔽 5 路，再执行 else 分支屏蔽 3 路，最坏仅剩 1/8 峰值性能](/assets/slides/lec02/slide-052.jpg)

**屏蔽（丢弃）ALU 的输出**（Mask (discard) output of ALU）：SIMD 硬件通过**向量掩码**（predication / masking）解决条件分支问题——依次把两条分支路径都走一遍，在每条路径上屏蔽掉不应执行该路径的通道：

1. **执行 `if` 分支的 3 条语句**（右侧橙黄色高亮：`t = t * t`、`t = t * 50.0`、`t = t + 100.0`）：
   - `ALU 1, 2, 4`（判定为 `T`）正常计算并写回结果（黄色实块）；
   - `ALU 3, 5, 6, 7, 8`（判定为 `F`）被掩码屏蔽（红色叉号 `×`），其计算结果被丢弃。
2. **随后执行 `else` 分支的 2 条语句**（右侧浅蓝色高亮：`t = t + 30.0`、`t = t / 10.0`）：
   - `ALU 3, 5, 6, 7, 8`（判定为 `F`）正常计算并写回结果（浅蓝色实块）；
   - `ALU 1, 2, 4`（判定为 `T`）被掩码屏蔽（红色叉号 `×`）。

- **底部关键警示**：
  - **并非所有 ALU 都在做有用功！**（Not all ALUs do useful work! 本例 5 个分支周期内总计 $8 \times 5 = 40$ 个 ALU 周期，但仅 $3 \times 3 + 5 \times 2 = 19$ 个做了有用功，利用率不足 50%。）
  - **最坏情况：仅达到峰值性能的 1/8！**（Worst case: 1/8 peak performance——当 8 个通道中只有 1 个通道进入极长的分支体，其余 7 个通道全程陪跑闲置时即退化至 $1/8$。）

---

### Slide 053 · 分支汇合后：恢复全速满载执行

![Slide 053：if/else 分支结束后所有 8 个 ALU 重新汇合，恢复满载全速执行](/assets/slides/lec02/slide-053.jpg)

**分支结束之后：恢复全速性能继续执行**（After branch: continue at full performance）。一旦 `if` 和 `else` 两条路径都执行完毕，控制流在 `<resume unconditional code>` 与 `y[i] = t;` 处重新汇合（reconverge），所有 8 个 ALU 再次同时解除屏蔽，回到 100% 全宽并行状态。

---

### Slide 054 · 课堂分组讨论题：如何用单条 `if` 构造最坏 SIMD 性能？

![Slide 054：课堂讨论题——仅用一条 if 语句构造 8 宽 SIMD 处理器最坏性能（1/8 峰值）的代码](/assets/slides/lec02/slide-054.jpg)

**课堂讨论题**（Breakout question）：
- **问题**：你能想出一段代码，使它在 8 宽 SIMD 执行的处理器上呈现出**最坏情况性能**吗？（Can you think of piece of code that yields the worst case performance on a processor with 8-wide SIMD execution?）
- **红色提示**：你能**仅使用一条 `if` 语句**就构造出来吗？（Hint: can you create it using only a single "if" statement?）
- **参考思路解析**：只需让每组 8 个并行元素中**恰好只有 1 个元素**满足 `if` 条件，且该 `if` 分支内部包含大量计算（例如一个长循环或繁重运算），而 `else` 分支为空（或几乎不做工作），例如：

```c
forall (int i from 0 to N) {
  float t = x[i];
  if (i % 8 == 0) {
    // 仅 1 个通道命中，在此执行极耗时的密集计算
    for (int k = 0; k < 10000; k++) { t = t * 1.001f + 0.5f; }
  }
  y[i] = t;
}
```

在执行上述 `if` 分支体期间，其余 7 个 ALU 通道全程处于被屏蔽空转状态，整段程序的实际计算吞吐趋近于峰值的 $1/8$。

---

### Slide 055 · 常见专业术语：指令流一致性与发散执行

![Slide 055：并行计算核心术语——指令流一致性（Coherent execution）与发散执行（Divergent execution）](/assets/slides/lec02/slide-055.jpg)

**一些常见术语**（Some common jargon）：
- **指令流一致性 / 一致执行**（Instruction stream coherence / "coherent execution"）：
  - 指程序的这样一种属性：**相同的指令序列作用于大量数据元素**（Property of a program where the same instruction sequence applies to many data elements）。
  - 一致执行对于高效利用 **SIMD 处理资源**来说是**必需的**（Coherent execution IS NECESSARY for SIMD processing resources to be used efficiently）。
  - 一致执行对于跨**不同核心**的高效并行化来说**并非必需**，因为每个物理核心都拥有自己独立的取指/译码单元，可以从各自线程的指令流中取出并执行完全不同的指令（Coherent execution IS NOT NECESSARY for efficient parallelization across different cores, since each core has the capability to fetch/decode a different instructions from their thread's instruction stream）。
- **发散执行**（"Divergent" execution）：
  - 指程序中**缺乏指令流一致性**的现象（A lack of instruction stream coherence in a program），典型诱因即同一向量/线程束内不同数据元素走向不同条件分支。

---

### Slide 056 · 现代 CPU 中的 SIMD 执行与“显式 SIMD”

![Slide 056：现代 CPU 的 SIMD 指令集示例（AVX2、AVX512、ARM Neon）与显式 SIMD 概念](/assets/slides/lec02/slide-056.jpg)

**SIMD 执行：现代 CPU 实例**（SIMD execution: modern CPU examples）：
- **Intel AVX2 指令集**：256 位向量运算，可处理 $8 \times 32\text{ bit}$ 或 $4 \times 64\text{ bit}$（即 8 宽单精度浮点向量）；
- **Intel AVX512 指令集**：512 位向量运算，可处理 $16 \times 32\text{ bit}$ 等；
- **ARM Neon 指令集**：128 位向量运算，可处理 $4 \times 32\text{ bit}$ 等。
- **向量指令由编译器生成**（Instructions are generated by the compiler），常见三种来源途径：
  1. 程序员通过内建函数（intrinsics）**显式要求** SIMD 并行；
  2. 通过并行语言语义（例如前文的 `forall` 构造）向编译器**传达**并行性；
  3. 由“**自动向量化**”编译器（auto-vectorizing compiler）通过对普通循环执行数据依赖分析自行**推断**并行性。
- **核心术语：显式 SIMD**（"explicit SIMD"）：SIMD 并行化是在**编译期**完成的（performed at compile time）——你可以直接反汇编检查生成的程序二进制文件，在里面清清楚楚地看到 SIMD 向量指令（如 `vstoreps`、`vmulps` 等）。

---

### Slide 057 · 现代 GPU 中的 SIMD 执行与“隐式 SIMD”

![Slide 057：现代 GPU 的隐式 SIMD 执行机制与高达 1/32 的分支发散代价](/assets/slides/lec02/slide-057.jpg)

**许多现代 GPU 上的 SIMD 执行**（SIMD execution on many modern GPUs）：
- **隐式 SIMD**（"Implicit SIMD"）：
  - 编译器生成的二进制代码中包含的是**标量指令**（scalar instructions）；
  - 但在运行时，处理器始终将程序的 **$N$ 个实例捆绑在一起**同时运行（$N$ instances of the program are always run together on the processor）；
  - 由**硬件**（而非编译器）负责在 SIMD ALU 上，把来自多个程序实例的同一条指令同时作用到各自不同的数据上。
- 大多数现代 GPU 的 SIMD 宽度在 **8 到 32** 之间（例如 NVIDIA GPU 的 Warp 宽度为 32）：
  - **发散执行可能带来极其严重的性能后果**：写得糟糕的代码可能只跑出机器峰值计算能力的 **$1/32$**！（poorly written code might execute at 1/32 the peak capability of the machine!）
- **底部提示**：TL;DR —— 欲深入了解细节，请参阅 Kayvon 提供的补充进阶视频（supplemental "going farther" video）。

---

### Slide 058 · 阶段小结：三种不同形态的并行执行

![Slide 058：阶段总结——超标量、SIMD 与多核三种并行执行形态的本质区别](/assets/slides/lec02/slide-058.jpg)

**总结：三种不同形式的并行执行**（Summary: three different forms of parallel execution）：

| 并行形态 | 作用范围 | 硬件机理 | 并行性发现/表达方式 |
| :--- | :--- | :--- | :--- |
| **超标量**（Superscalar） | 单核内部、单条指令流内 | 挖掘指令级并行（ILP），同时处理来自**同一指令流的不同指令** | 运行时由**硬件自动发现** |
| **SIMD** | 单核内部、多数据通道 | 多个 ALU 受**同一条指令**控制，将取指/译码开销分摊到众多 ALU 上，极适合数据并行负载 | 编译期向量化（**显式 SIMD**）或运行期硬件动态打包（**隐式 SIMD**） |
| **多核**（Multi-core） | 跨多个处理器核心 | 提供**线程级并行**（TLP），每个核心同时执行一条**完全不同的指令流** | **软件创建线程**以向硬件暴露并行性（如通过线程 API） |

---

### Slide 059 · 结构对比图：单核超标量 vs 双核 vs SIMD 四核

![Slide 059：三种并行微架构横向对照——单核双发射超标量、标量双核与 8 宽 SIMD 四核](/assets/slides/lec02/slide-059.jpg)

本页将前述三种处理器抽象画在同一张画布上进行直观对比：
- **左上——单核超标量处理器**（My single core, superscalar processor）：2 套 `Fetch/Decode`、2 个 `Exec`、1 份 `Execution Context`，每个时钟周期最多从**单条指令流**中执行**两条指令**（前提是这两条指令彼此独立）。
- **左下——双核处理器**（My dual-core processor）：2 个独立核心，每核 1 套 `Fetch/Decode`、1 个 `ALU`、1 份 `Execution Context`，在**每个核心上**每周期各从一条指令流中执行 1 条指令。
- **右侧——SIMD 四核处理器**（My SIMD quad-core processor）：4 个独立核心，每核配 1 套 `Fetch/Decode`、8 个 SIMD ALU 与向量 `Execution Context`，在**每个核心上**每周期各从一条指令流中执行 1 条 **8 宽 SIMD 指令**（全芯片单周期共可推进 $4 \times 8 = 32$ 个数据元素）。

---

### Slide 060 · 真实 CPU 算力拆解：四核 Intel i7-7700K（Kaby Lake）

![Slide 060：Intel Core i7-7700K（Kaby Lake）四核 CPU 算力结构——4 核 × 3 组 8 宽 SIMD × 4.2 GHz = 400 GFLOPs](/assets/slides/lec02/slide-060.jpg)

**实例：四核 Intel i7-7700K CPU（Kaby Lake）**（Example: four-core Intel i7-7700K CPU (Kaby Lake)）：
- 真实芯片同时融合了**多核 + 超标量 + SIMD** 三种并行机制！
- **微架构拆解**：
  - 全芯片 **4 个核心**（`Core 1` 至 `Core 4`）；
  - 每个核心内置 **3 组 8 宽 SIMD ALU**（支持 AVX2 指令）以及对应的 3 组 `Fetch/Decode` 路径（体现核内超标量并发能力）。
- **理论峰值浮点算力计算**：

$$4\text{ cores} \times 8\text{-wide SIMD} \times 3 \times 4.2\text{ GHz} \approx 400\text{ GFLOPs}$$

（精确值为 $4 \times 8 \times 3 \times 4.2 = 403.2\text{ GFLOPs}$，讲义约计为 400 GFLOPs。）
- **底部脚注（\*）**：图中仅画出了 AVX 浮点数学运算单元及其取指/译码单元（该核心此外还拥有额外的整数运算能力）。

---

### Slide 061 · 真实 GPU 算力拆解：NVIDIA V100 GPU

![Slide 061：NVIDIA V100 GPU 芯片架构——80 个 SM 核心与 6 MB 共享 L2 缓存，16 TFLOPs](/assets/slides/lec02/slide-061.jpg)

**实例：NVIDIA V100 GPU**（Example: NVIDIA V100 GPU）：
- 芯片主体由整齐排列的 **80 个“SM”核心**（$8 \text{ 行} \times 10 \text{ 列}$）以及底部共享的 **L2 缓存**（6 MB）构成。
- **算力与功耗量级**：每个 SM 等效拥有 128 个 SIMD 算术通道（按单周期 FMA 算术操作计数，运行在 1.6 GHz 主频下）：

$$80\text{ SMs} \times 128 \times 1.6\text{ GHz} \approx 16\text{ TFLOPs}\quad (\sim 250\text{ Watts})$$

（注：V100 每个 SM 含 64 个 FP32 核心，每核心每周期可执行 1 次 FMA 即 2 次浮点运算，等效 $64 \times 2 = 128$ 次浮点操作/周期；$80 \times 128 \times 1.53\text{–}1.6\text{ GHz} \approx 15.7\text{–}16.4\text{ TFLOPs}$。）与 CPU 的 400 GFLOPs 相比，算力相差整整 40 倍！

---

## 五、内存延迟挑战与核心思想三：硬件多线程与延迟隐藏（Slides 062–088）

### Slide 062 · 第二部分导言：访问内存

![Slide 062：第二部分封面——访问内存（Part 2: accessing memory）](/assets/slides/lec02/slide-062.jpg)

**第二部分：访问内存**（Part 2: accessing memory）。在搞清处理器如何通过多核、超标量和 SIMD 堆积海量计算单元之后，接下来课程转向决定实际性能的另一半关键拼图——**如何给如此饥渴的算力喂饱数据，应对漫长的内存访问延迟**。

---

### Slide 063 · 复习缓存层次：缩短停顿并供给高带宽

![Slide 063：多核处理器缓存层次——每核私有 L1（32KB）与 L2（256KB）、共享 L3（8MB）及 38 GB/sec DDR4 DRAM](/assets/slides/lec02/slide-063.jpg)

**缓存缩短停顿长度（降低内存访问延迟）**（Caches reduce length of stalls (reduce memory access latency)）：
- 当处理器访问的数据常驻缓存时，运行效率很高；
- **红色重点强调**：缓存**只有在访问处理器最近访问过的数据时**，才能有效降低内存访问延迟！（Caches reduce memory access latency *when accessing data that they have recently accessed!* \*）
- **图示多核存储拓扑**：`Core 1` 至 `Core N` 各自拥有私有的 `L1 cache (32 KB)` 与 `L2 cache (256 KB)`，所有核心共同访问片上共享的 `L3 cache (8 MB)`，再经约 `38 GB/sec` 的内存总线连接到容量为数 GB 级别的片外 `Memory (DDR4 DRAM)`。
- **底部脚注（\*）**：缓存同时也提供高带宽的数据传输能力（Caches also provide high bandwidth data transfer）。

---

### Slide 064 · 回顾：极长的数据访问延迟

![Slide 064：再次回顾 Intel Kaby Lake（4 GHz）各级存储访问延迟（4 / 12 / 38 / ~248 周期）](/assets/slides/lec02/slide-064.jpg)

**回顾：[极其]漫长的数据访问延迟**（Recall: [very] long latency of data access）：再次重申 Intel Kaby Lake（4 GHz）各级存储延迟数据——L1 缓存 **4** 周期、L2 缓存 **12** 周期、L3 缓存 **38** 周期、DRAM（最佳情况）**~248** 周期。一旦缓存未命中，核心就会面临高达数百周期的漫长停顿。

---

### Slide 065 · 回顾顺序扫描访问模式与课堂讨论题

![Slide 065：回顾 16 字节数组顺序遍历缓存行为与三条容量未命中讨论题](/assets/slides/lec02/slide-065.jpg)

**回顾这一访问模式**（Recall this access pattern）：程序先完整顺序读取 16 字节数组一遍，随后再次读取整个数组。缓存假设同前（总容量 8 字节，4 字节/行，共 2 行，LRU 替换策略）。右侧表格红色高亮了首次访问 `0x0`（`"cold miss", load 0x0`）与第二轮再次访问 `0x0`（`"capacity miss", load 0x0 (evict 0x8)`）。

左侧下方提出三条**课堂讨论题**（Discussion Questions）：
1. **为什么第二次读取地址 `0x0` 时没有命中？**（Why is there no "hit" on second read of address 0x0?）
   - **解析**：缓存只能容纳 2 行（8 字节），第一轮遍历到 `0x8` 和 `0xC` 时，`Line 0x0` 与 `Line 0x4` 已被 LRU 策略逐一驱逐出缓存；当第二轮回读 `0x0` 时，缓存中只留有 `Line 0x8` 与 `Line 0xC`，因此发生**容量未命中**（capacity miss）。
2. **那紧接着第二次读取地址 `0x4` 呢？**（What about second read of address 0x4?）
   - **解析**：同样发生**容量未命中**！因为读取 `0x0` 时驱逐了 `Line 0x8`（缓存变为 `[0x0, 0xC]`），`Line 0x4` 早在上一轮加载 `0xC` 时就被驱逐了，于是紧接着读 `0x4` 又会驱逐 `0xC`，引发连锁“**缓存抖动**”（thrashing）——整个第二轮遍历每一行开头都会未命中！
3. **如果缓存容量扩大到 4 行（16 字节），你的答案会改变吗？**（Would your answer change if the cache had a capacity of 4 lines?）
   - **解析**：会彻底改变！容量为 4 行时，整个 16 字节数组（4 个缓存行）可以完整常驻缓存中，第一轮加载完毕后不再发生任何驱逐，第二轮读取 `0x0`、`0x4` 及后续所有字节将 **100% 全部命中**。

---

### Slide 066 · 数据预取（Data Prefetching）：通过预测隐藏延迟

![Slide 066：硬件数据预取机制——提前猜测访存地址并发起加载，使数据在指令需要前抵达缓存](/assets/slides/lec02/slide-066.jpg)

**数据预取减少停顿（隐藏延迟）**（Data prefetching reduces stalls (*hides* latency)）：
- 许多现代 CPU 都内置专门硬件逻辑，用于**猜测程序未来将要访问哪些数据**，并将其提前“**预取**”（pre-fetching）到缓存中：
  - 通过在运行时动态分析程序的内存访问模式（例如固定步长顺序扫描）来做出地址预测。
- **预取之所以能减少停顿，是因为当指令真正访问数据时，数据已经提前抵达并驻留在缓存中了**。

图示执行时序直观展示了预取效果：

```asm
predict value of r2, initiate load   --+  （提前发起预取）
predict value of r3, initiate load   --+-+（提前发起预取）
...                                    | |
...                                    | |
...       <--- data arrives in cache --+ |（数据提前抵达缓存）
...                                      |
...       <--- data arrives in cache ----+（数据提前抵达缓存）
...
ld  r0, mem[r2]   ]  这两条 load 均直接命中缓存！（These loads are cache hits）
ld  r1, mem[r3]   ]
add r0, r0, r1
```

- **右侧重要提示**（Note）：**如果预取器的猜测是错误的，预取反而会降低性能**——它既浪费宝贵的内存带宽，又会挤占有用数据、**污染缓存**（consumes bandwidth, pollutes caches）。

---

### Slide 067 · 缓存与预取双双失效的困境

![Slide 067：当数据既未在近期访问过又无法预测访问地址（如间接数组索引）时的访存困境](/assets/slides/lec02/slide-067.jpg)

本页抛出一个尖锐问题：
- **如果数据近期并未被读取过（因此不在缓存中）**，**而且下一份要读取的数据地址又不容易预测，该怎么办？**（But what if data hasn't been read recently, so does not reside in cache? And the next piece of data to read is not easily predictable?）

```c
int x = some_function();
int y = A[x];
```

面对这种不可预测的随机/间接访存，大缓存帮不上忙，硬件预取器也无从下手——等待数百周期的 DRAM 延迟似乎无可避免。我们还能怎么避免处理器干等？

---

### Slide 068 · 生活类比：洗衣服与做饭中的重叠等待

![Slide 068：生活类比——洗衣服与做饭时在等待某项耗时任务期间穿插做其他事情](/assets/slides/lec02/slide-068.jpg)

本页用两张生动的生活照片给出直观启发：
- **左图**：**想想你洗衣服的时候……**（Consider doing your laundry... ，图片来源：The Odyssey Online）——把衣服放进洗衣机后，你不会傻站在滚筒前干等 45 分钟，而是趁洗衣机运转的空档去写作业或处理别的活。
- **右图**：**或者做一顿饭的时候……**（Or cooking a meal... ，图片来源：Escoffier）——锅里炖着汤等待烧开的间隙，大厨不会呆站着盯着锅，而是转身切菜、备料或炒另一道菜。

计算机体系结构解决不可避免的高延迟访存，靠的正是同样的智慧！

---

### Slide 069 · 核心思想三：多线程减少停顿

![Slide 069：核心思想 #3——在同一核心上交错执行多个线程以隐藏访存停顿](/assets/slides/lec02/slide-069.jpg)

**多线程减少停顿**（Multi-threading reduces stalls）——引出本讲的**核心思想 #3**（Idea #3）：
- **在同一个处理器核心上交错处理多个线程，以隐藏停顿**（interleave processing of multiple threads on the same core to hide stalls）；
- **核心口诀**：**如果你当前所在的线程无法继续向前推进……那就马上切去干另一个线程的活！**（If you can't make progress on the current thread... work on another one）。

---

### Slide 070 · 多线程隐藏停顿动画（1）：单核单线程基线

![Slide 070：单核单线程基线——1 个 8 宽 SIMD 核心只存 1 份执行上下文，运行 Thread 1 处理元素 0..7](/assets/slides/lec02/slide-070.jpg)

**用多线程隐藏停顿**（Hiding stalls with multi-threading）——动画第 1 帧：
- 右侧是 **1 个单线程核心**（`1 Core (1 thread)`）：1 套 `Fetch/Decode`、8 个 SIMD ALU（`ALU 0`–`ALU 7`）以及 **1 份**执行上下文（`Exec Ctx`）。
- 左侧时间轴上，`Thread 1` 正在处理数组元素 `0 ... 7`。

---

### Slide 071 · 多线程隐藏停顿动画（2）：单核配置 4 份硬件线程上下文

![Slide 071：单核 4 硬件线程——核心内维持 4 份独立执行上下文（编号 1 到 4），同时持有 4 个线程状态](/assets/slides/lec02/slide-071.jpg)

动画第 2 帧：我们在**同一个核心**内增加多份硬件执行上下文存储（但 `Fetch/Decode` 仍为 1 套、ALU 仍为 8 个，算力单元总数不变！），构成 **1 Core (4 hardware threads)**：
- 芯片内常驻 4 个硬件线程的完整寄存器状态（编号 **1、2、3、4**），分别对应左侧的 4 个线程：
  - `Thread 1`：处理元素 `0 ... 7`；
  - `Thread 2`：处理元素 `8 ... 15`；
  - `Thread 3`：处理元素 `16 ... 23`；
  - `Thread 4`：处理元素 `24 ... 31`。
- 初始时刻，核心先开始执行 `Thread 1`。

---

### Slide 072 · 多线程隐藏停顿动画（3）：Thread 1 遇访存停顿

![Slide 072：Thread 1 触发访存停顿（Stall），在漫长等待后才重新进入就绪状态（Runnable）](/assets/slides/lec02/slide-072.jpg)

动画第 3 帧：`Thread 1` 执行不久便遇到一次高延迟内存访问，触发**停顿**（`Stall`，黄色爆炸标记）。此后很长一段时间（黄色渐变长条）它都在等待内存返回数据，直到数据到达后才重新变为**可运行**（`Runnable`）状态。

---

### Slide 073 · 多线程隐藏停顿动画（4）：四线程流水交错填满空档

![Slide 073：四个硬件线程轮流交错运行——任一线程停顿时立即切换执行下一线程，大幅填满 ALU 空闲时间](/assets/slides/lec02/slide-073.jpg)

动画第 4 帧展示了硬件多线程交错调度的完整威力：
- 当 `Thread 1` 发生 `Stall` 时，核心**立即零开销切换到 `Thread 2`**（由于 4 份上下文都直接保存在片上寄存器里，无需把寄存器倒腾到内存！）；
- 当 `Thread 2` 也发起访存并 `Stall` 时，核心立刻切到 `Thread 3`；
- 当 `Thread 3` `Stall` 时，核心立刻切到 `Thread 4`；
- 等 `Thread 4` 也进入 `Stall` 时，`Thread 1` 早已收到数据变为 `Runnable`，于是核心立即切回 `Thread 1` 完成收尾（`Done!`），随后顺次完成 `Thread 2`（`Done!`）、`Thread 3`、`Thread 4`。
- **结果**：尽管每个线程自身依然要忍受漫长的访存延迟，但处理器核心的 8 个 ALU 几乎全程保持忙碌，吞吐量成倍跃升！

---

### Slide 074 · 吞吐量计算的本质权衡：单线程延迟 vs 系统总吞吐

![Slide 074：吞吐量导向系统的核心权衡——容忍单个线程完工变慢，换取多线程整体吞吐最大化](/assets/slides/lec02/slide-074.jpg)

**吞吐量计算：一种权衡**（Throughput computing: a trade-off）：
- **右侧红色核心理念**（Key idea of throughput-oriented systems）：**为了在运行多个线程时提升整个系统的总吞吐量，可以接受延长任意单个线程完成其工作所需的时间**（Potentially increase time to complete work by any one thread, in order to increase overall system throughput when running multiple threads.）。
- **图示细节标注**：仔细看左侧 `Thread 1` 在 `Runnable` 之后、恢复执行之前的那一段空白区间（括号标出）——**在这段时间里，`Thread 1` 其实已经处于可运行（`Runnable`）状态，但它并没有立即被处理器核心执行**，因为核心此时正在执行另一个线程（例如 `Thread 4`）的指令！这就是为了整体高吞吐付出的单线程响应延迟代价。

---

### Slide 075 · 天下没有免费的午餐：片上执行上下文存储是有限资源

![Slide 075：没有免费的午餐——核心内用于存放执行上下文或 L1 缓存的片上存储面积是有限资源](/assets/slides/lec02/slide-075.jpg)

**天下没有免费的午餐：存储执行上下文的代价**（No free lunch: storing execution contexts）：
- 既然多线程能如此有效地隐藏延迟，为什么不无限增加硬件线程数呢？
- 请将片上用于保存执行上下文（或者用作 L1 缓存）的存储空间视为**总量有限的宝贵资源**（Consider on-chip storage of execution contexts as a finite resource，图中核心下方一整块蓝灰色大容量片上存储区标为 `Context storage (or L1 cache)`）。

---

### Slide 076 · 方案 A：大量小上下文（强延迟隐藏能力）

![Slide 076：将有限片上存储切分为 16 个小型硬件线程上下文——强延迟隐藏能力，但每线程工作集小](/assets/slides/lec02/slide-076.jpg)

**大量小上下文（强延迟隐藏能力）**（Many small contexts (high latency hiding ability)）：
- 将同一块有限的片上存储划为 **16 个硬件线程**（编号 `1` 至 `16`）；
- **优点**：多达 16 个并发线程轮转，具备极强的延迟隐藏能力；
- **代价**：每个线程分到的寄存器/片上存储空间很小，仅能容纳**较小的工作集**（storage for small working set per thread）。如果单个线程需要的局部变量/寄存器太多，就会被迫溢出到慢速主存。

---

### Slide 077 · 方案 B：少量大上下文（弱延迟隐藏能力）

![Slide 077：将同一片上存储切分为 4 个大型硬件线程上下文——每线程工作集大，但延迟隐藏能力弱](/assets/slides/lec02/slide-077.jpg)

**四个大上下文（弱延迟隐藏能力）**（Four large contexts (low latency hiding ability)）：
- 将同样大小的片上存储改为只划给 **4 个硬件线程**（编号 `1` 至 `4`）；
- **优点**：每个线程拥有宽裕的片上存储，可容纳**较大的工作集**（storage for large working set per thread）；
- **代价**：仅有 4 个线程可用于交错调度，延迟隐藏能力显著下降。

Slide 076 与 Slide 077 构成了 GPU（大量轻量线程、高延迟隐藏）与 CPU（少量重量线程、大缓存与大工作集）设计哲学的根本分野！

---

### Slide 078 · 量化练习：双硬件线程核心模型

![Slide 078：练习模型——单核双硬件线程处理器，拥有两套独立寄存器上下文与共享 ALU](/assets/slides/lec02/slide-078.jpg)

**练习：考察一个简单的双线程核心**（Exercise: consider a simple two-threaded core）：
- **硬件规格**：单核处理器，支持多线程的核心（2 个硬件线程）。每个时钟周期可以从其中一个硬件线程运行**一条标量指令**（Single core processor, multi-threaded core (2 threads). Can run one scalar instruction per clock from one of the hardware threads）。
- **图示部件**：顶部连接 `Memory` 与 `Data Cache`，核内含 1 套 `Fetch/Decode`、1 个 `ALU (Execution unit)`，以及 2 套彼此独立的硬件执行上下文：`Execution Context 0 (HW thread)` 与 `Execution Context 1 (HW thread)`，每套上下文各自维护专属的 `PC`（程序计数器）和通用寄存器 `R0`–`R7`。

---

### Slide 079 · 核心利用率计算（1 个线程）：20%

![Slide 079：单线程时间线——执行 3 周期算术后停顿 12 周期访存，核心利用率仅为 3/15 = 20%](/assets/slides/lec02/slide-079.jpg)

**核心利用率是多少？（单线程情况）**（What is the utilization of the core? (one thread)）：
- **工作负载假设**：每个线程反复执行 **3 条算术指令**（每条占 1 周期，蓝色块），紧接着执行 1 条**内存加载指令**（延迟为 **12 个周期**，淡红色 `stall` 块）。
- 在仅运行 `Thread 0` 时，每 15 个时钟周期构成一个重复节拍：周期 `0–3` 计算、周期 `3–15` 停顿等待；周期 `15–18` 计算、周期 `18–30` 停顿……
- 核心利用率仅为：

$$\text{Utilization} = \frac{3}{3 + 12} = \frac{3}{15} = 20\%$$

---

### Slide 080 · 核心利用率计算（2 个线程）：40%

![Slide 080：双线程交错时间线——Thread 0 停顿时切至 Thread 1 执行 3 周期，利用率翻倍至 6/15 = 40%](/assets/slides/lec02/slide-080.jpg)

**核心利用率是多少？（双线程情况）**（What is the utilization of the core? (two threads)）：
- 保持相同工作负载（3 周期算术 + 12 周期访存延迟），现在核心上运行 `Thread 0` 与 `Thread 1` 两个线程：
  - 周期 `0–3`：执行 `Thread 0`；
  - 周期 `3–6`：`Thread 0` 进入访存停顿，核心立刻切去执行 `Thread 1`；
  - 周期 `6–15`：两个线程均处于停顿状态，核心空闲 9 周期；
  - 周期 `15`：`Thread 0` 访存返回，新一轮循环开始。
- 核心利用率翻倍至：

$$\text{Utilization} = \frac{6}{15} = 40\%$$

---

### Slide 081 · 课堂提问：达到 100% 利用率需要几个线程？

![Slide 081：课堂提问——在 3 周期算术与 12 周期访存延迟下，需要多少线程才能达到 100% 核心利用率](/assets/slides/lec02/slide-081.jpg)

**需要多少个线程才能实现 100% 核心利用率？**（How many threads are needed to achieve 100% utilization?）

已知单线程每轮占 3 周期计算、12 周期停顿（总周期长度 $3 + 12 = 15$），要完全填满 `Thread 0` 长达 12 个周期的停顿窗口，需要再安排多少个同类线程轮番顶上？直观计算可得 $12 / 3 = 4$ 个额外线程，加上 `Thread 0` 本身共需 **5 个线程**。

---

### Slide 082 · 答案揭晓：需要 5 个线程达到 100% 利用率

![Slide 082：5 线程交错排布时间线——Threads 0 到 4 严丝合缝填满 15 周期节拍，实现 100% 核心利用率](/assets/slides/lec02/slide-082.jpg)

**需要 5 个线程才能获得 100% 利用率**（Five threads needed to obtain 100% utilization）：
- 周期 `0–3` 执行 `Thread 0`；
- 周期 `3–6` 执行 `Thread 1`；
- 周期 `6–9` 执行 `Thread 2`；
- 周期 `9–12` 执行 `Thread 3`；
- 周期 `12–15` 执行 `Thread 4`；
- 恰在周期 `15` 时，`Thread 0` 的 12 周期访存刚好完成，无缝接力进入下一轮计算！核心在任意时钟周期都处于工作状态，利用率达到 **100%**。

---

### Slide 083 · 超额线程无额外吞吐收益（已达 100% 利用率）

![Slide 083：8 个线程在单核上调度时间线——核心利用率仍为 100%，但各线程需在就绪态额外排队等待](/assets/slides/lec02/slide-083.jpg)

**增加更多线程不会带来额外吞吐收益（利用率已经达到 100%）**（Additional threads yield no benefit (already 100% utilization)）：
- 图中将线程数增至 8 个（`Thread 0` 至 `Thread 7`）。
- 观察 `Thread 0` 的时间线：其访存停顿在周期 `15` 已经结束，但周期 `15–24` 核心正在依次执行 `Thread 5`、`Thread 6`、`Thread 7`，因此 `Thread 0` 只能在**可运行但未执行**的灰色空档中干等 9 个周期，直到周期 `24` 才轮到自己继续运行。
- **结论**：系统总吞吐维持在 **100%** 上限无法再涨（`Still 100%`），继续堆积过多线程不仅没有提升吞吐，反而拉长了单线程完成延迟，并加剧了片上寄存器与缓存资源的竞争。

---

### Slide 084 · 变式提问：算术指令加倍为 6 条时，需要几个线程？

![Slide 084：变式问题——每个线程改为执行 6 条算术指令后跟 12 周期访存，达到 100% 利用率需几个线程](/assets/slides/lec02/slide-084.jpg)

**现在需要多少个线程才能达到 100% 利用率？**（How many threads are needed to achieve 100% utilization?）
- **新工作负载假设**：每个线程现在执行 **6 条算术指令**（蓝色计算段翻倍为 6 周期），随后依然执行 1 条**延迟为 12 周期**的内存加载指令（`Thread 0` 在周期 `0–6` 计算、周期 `6–18` 停顿）。

---

### Slide 085 · 答案揭晓：只需 3 个线程即可达到 100% 利用率

![Slide 085：3 线程时间线——每线程 6 周期算术与 12 周期访存，仅需 3 个线程即填满 18 周期节拍实现 100% 利用率](/assets/slides/lec02/slide-085.jpg)

**现在只需要 3 个线程就能达到 100% 利用率！**（Now only three threads needed for 100% utilization?）
- 周期 `0–6`：`Thread 0` 计算；
- 周期 `6–12`：`Thread 1` 计算；
- 周期 `12–18`：`Thread 2` 计算；
- 周期 `18`：`Thread 0` 的 12 周期访存正好结束，立刻无缝接上！总节拍为 $6 + 12 = 18$ 周期，仅需 $18 / 6 = 3$ 个线程就达到了 **100% 核心利用率**。
- **底部思考题**：**更高的“算术指令数与访存延迟之比”如何影响隐藏延迟所需的线程数？**（How does a higher ratio of math instructions to memory latency affect the number of threads needed for latency hiding?）
  - **定量规律**：若每线程每轮做 $C$ 周期计算并伴随 $L$ 周期访存延迟，则完全隐藏延迟所需的最少线程数为：

$$N_{\text{threads}} = \left\lceil 1 + \frac{L}{C} \right\rceil$$

计算访存比（即算术强度）越高，隐藏相同内存延迟所需的硬件线程数就越少。

---

### Slide 086 · 核心收获（要点 1）：多线程不改变访存延迟，而是消除利用率损失

![Slide 086：核心收获要点 1——硬件多线程避免停顿浪费核心利用率，但不缩短单次访存本身的延迟](/assets/slides/lec02/slide-086.jpg)

**核心收获（要点 1）**（Takeaway (point 1)）：
- 拥有多个硬件线程的处理器，能够在某个线程必须等待长延迟操作完成时，通过转而执行其他线程的指令来**避免核心停顿**。
- **关键澄清**（Note）：**多线程并不会改变内存操作本身的延迟**（访存依然要花同样多的周期），它只是让这段延迟不再导致处理器核心利用率下降（the latency of the memory operation is not changed by multi-threading, it just no longer causes reduced processor utilization）。

---

### Slide 087 · 核心收获（要点 2）：算术强度越高，隐藏停顿所需线程越少

![Slide 087：核心收获要点 2——多线程靠执行其他线程的算术指令隐藏访存延迟，算术越密集所需线程越少](/assets/slides/lec02/slide-087.jpg)

**核心收获（要点 2）**（Takeaway (point 2)）：
- 多线程处理器本质上是靠**执行来自其他线程的算术运算**来隐藏内存延迟的（A multi-threaded processor hides memory latency by performing arithmetic from other threads）。
- 因此，**每次内存访问伴随更多算术运算的程序，只需要更少的线程就能把内存停顿隐藏起来**（Programs that feature more arithmetic per memory access need fewer threads to hide memory stalls）。

---

### Slide 088 · 硬件支持的多线程：交错多线程 vs 同时多线程（SMT）

![Slide 088：硬件多线程的两种实现机制——交错多线程（IMT/时间多线程）与同时多线程（SMT，如 Intel 超线程）](/assets/slides/lec02/slide-088.jpg)

**硬件支持的多线程**（Hardware-supported multi-threading）：
- **基本原理**：单个处理器核心在硬件上同时管理多个线程的执行上下文：
  - 核心拥有的 ALU 数量**并没有变多**——多线程只是在面对内存访问这类高延迟操作时，帮助我们更高效地利用现有的 ALU 资源；
  - 处理器硬件在每个时钟周期动态决定运行哪个线程。
- **交错多线程 / 时间多线程**（Interleaved multi-threading, a.k.a. temporal multi-threading）：
  - 即前几页幻灯片所描述的模型：在**每个时钟周期**，核心选择**某一个**线程，并在该核心的 ALU 上运行来自这个线程的指令。
- **同时多线程**（Simultaneous multi-threading, **SMT**）：
  - 在**同一个时钟周期**内，核心可以同时从**多个不同线程**中挑选指令，派发到核内不同的 ALU 上并行运行！
  - **典型工业实例**：**Intel 超线程技术**（Intel Hyper-threading，每个物理核心支持 2 个硬件线程）。
  - 更多细节请参阅课程线上提供的补充进阶视频（"going further videos"）。

---

## 六、真实处理器全貌剖析：虚构 16 核芯片、Intel Skylake 与 NVIDIA V100（Slides 089–095）

### Slide 089 · Kayvon 的虚构多核芯片：三大思想合体账单

![Slide 089：Kayvon 虚构多核芯片——16 核 × 8 宽 SIMD × 4 线程/核，需 512 份独立工作达到最大延迟隐藏](/assets/slides/lec02/slide-089.jpg)

**Kayvon 的虚构多核芯片**（Kayvon's fictitious multi-core chip）：现在把**多核 + SIMD + 硬件多线程**三大核心思想全部装进同一颗芯片里（右侧 $4 \times 4$ 阵列，每个核心含 1 套取指/译码、8 个 SIMD ALU 和 4 套硬件线程上下文）：

| 芯片维度 | 规格参数 | 含义说明 |
| :--- | :---: | :--- |
| 核心数 | **16 cores** | 16 个物理处理核心 |
| 每核 SIMD 宽度 | **8 SIMD ALUs / core** | 全芯片共 **128** 个 ALU |
| 每核硬件线程数 | **4 threads / core** | 每核驻留 4 套执行上下文 |
| 同一时刻正在执行的指令流 | **16 simultaneous instruction streams** | 每核心每周期执行 1 条指令流 |
| 全芯片总并发指令流 | **64 total concurrent instruction streams** | $16 \text{ cores} \times 4 \text{ threads/core} = 64$ |
| 实现最大延迟隐藏所需独立工作项 | **512 independent pieces of work** | $16 \times 4 \times 8 = 512$ |

要让这颗芯片同时吃满全部算力并发挥最大延迟隐藏能力，应用程序必须至少暴露出 **512 份彼此独立的数据工作项**！

---

### Slide 090 · 真实 CPU 核心深度剖析：Intel Skylake / Kaby Lake

![Slide 090：Intel Skylake/Kaby Lake 单核微架构——2 线程 SMT、6 路取指译码、4 标量 ALU 与 3 组 8 宽向量 ALU](/assets/slides/lec02/slide-090.jpg)

**实例：Intel Skylake / Kaby Lake 核心**（Example: Intel Skylake/Kaby Lake core）：
- **核心架构说明**（底部红色文字）：
  - **两路多线程核心**（2 个硬件线程：`Execution Context 0` 与 `Execution Context 1`）；
  - 每个核心每时钟周期最多可执行 **4 条独立的标量指令**，以及最多 **3 条 8 宽向量指令**（其中最多包含 **2 条向量乘法**或 **3 条向量加法**）。
- **图示微架构部件**（`Core 0`）：
  - **缓存层级**：核内顶部配备私有 `L2 Data Cache` 与 `L1 Data Cache`；
  - **前端调度**：`instruction selection` 指令选择逻辑下接 **6 路 `Fetch/Decode`**；
  - **执行单元阵列**：
    - 左侧 **4 个标量 ALU**：其中前 2 个支持浮点加法或乘法（`scalar ALU: FP ADD or MUL`），后 2 个为通用标量 ALU（`(scalar ALU)`）；
    - 右侧 **3 组 8 宽向量 ALU**：前 2 组支持向量乘法或加法（`8-wide vector ALU: MUL or ADD`），第 3 组支持向量加法（`8-wide vector ALU: ADD`）。
- **底部脚注**：图中未画出负责内存加载/存储（LD/ST）操作的专用执行单元（Not shown on this diagram: units for LD/ST operations）。

---

### Slide 091 · NVIDIA V100 裸片俯瞰：定位单个 SM

![Slide 091：NVIDIA V100 GPU 芯片裸片显微图——红框标出 80 个 SM 中的单个流多处理器](/assets/slides/lec02/slide-091.jpg)

**NVIDIA V100**：
- **SM = “流多处理器”**（SM = "Streaming Multi-processor"）。
- 右侧展示了 NVIDIA Volta 架构 V100 GPU 的真实芯片裸片显微图，左上角红框高亮标出了整片 80 个 SM 中的**单个 SM**——接下来我们将把它放大拆解到晶体管模块级。

---

### Slide 092 · GPU 极致吞吐架构：单个 NVIDIA V100 SM 内部全貌

![Slide 092：单个 NVIDIA V100 SM 内部微架构——4 个子核、64 个 Warp 上下文、256 KB 寄存器与 128 KB 共享内存/L1](/assets/slides/lec02/slide-092.jpg)

**GPU：极致吞吐导向的处理器**（GPUs: extreme throughput-oriented processors）——本页展示了**单个 NVIDIA V100 流多处理器（SM）单元**的完整内部微架构：

- **4 个对称子核（Sub-core / 处理分区）**：
  - 每个子核顶部有 1 套 **Warp 选择器 + 取指/译码单元**（`Warp Selector` + `Fetch/Decode`），每周期可从驻留在本子核的 16 个 Warp 中挑选一个就绪 Warp 发射指令；
  - 每个子核配备的 SIMD 功能单元阵列（底部图例对应颜色）：
    - **黄色**：**SIMD FP32 功能单元**，控制逻辑共享于 16 个单元（每周期执行 16 次单精度 `MUL-ADD`，注 1）；
    - **橙红色**：**SIMD INT 整数功能单元**，控制逻辑共享于 16 个单元（每周期执行 16 次整数 `MUL/ADD`，注 1）；
    - **暗红/棕红色**：**SIMD FP64 双精度功能单元**，控制逻辑共享于 8 个单元（每周期执行 8 次双精度 `MUL/ADD`，注 2）；
    - **深红色**：**Tensor Core 张量核心单元**（每个子核 2 组，专攻矩阵乘加）；
    - **绿色**：**Load/Store 访存单元**。
  - 底部脚注说明：
    - **注 1**（原图单星号）：**每 2 个时钟周期**完成 1 条 32 宽 SIMD 指令（one 32-wide SIMD operation every 2 clocks）；
    - **注 2**（原图双星号）：**每 4 个时钟周期**完成 1 条 32 宽 SIMD 指令（one 32-wide SIMD operation every 4 clocks）。
- **海量片上寄存器文件**：
  - 每个子核配备 **64 KB 寄存器**，整个 SM 总计高达 **256 KB 寄存器**（64 KB registers per sub-core; 256 KB registers in total per SM）；
  - 这些寄存器动态划分给最多 **64 个 Warp** 使用（图中四个子核分别管理 `Warp 0, 4, ..., 60`、`Warp 1, 5, ..., 61`、`Warp 2, 6, ..., 62`、`Warp 3, 7, ..., 63`，每个 Warp 含 32 条通道 `0..31`，每通道各自保存 `R0, R1, R2, ...`）。
- **片上缓存与共享内存**：底部横跨整个 SM 的统一存储为 **“共享”内存 + L1 缓存（共 128 KB）**（"Shared" memory + L1 cache storage (128 KB)）。
- **右侧核心并发账单**：
  - 每个 SM 支持 **64 个“Warp”执行上下文**；
  - **宽 SIMD 执行**：16 宽物理 SIMD ALU（分 2 个时钟周期执行完一条 32 宽逻辑 SIMD 指令）；
  - **单个 SM 并发处理的数据项上限**：

$$64\text{ warps} \times 32\text{ lanes/warp} = \text{多达 } 2048\text{ 个数据项并发处理}$$

---

### Slide 093 · NVIDIA V100 全芯片图景：163,840 个并发数据项与 900 GB/sec HBM

![Slide 093：NVIDIA V100 全芯片规模——80 个 SM 并发处理 163,840 个数据项，配备 6 MB L2 与 900 GB/sec 16 GB HBM](/assets/slides/lec02/slide-093.jpg)

**NVIDIA V100 全芯片视角**：
- V100 芯片上共有 **80 个 SM 核心**（图中 $8 \times 10$ 阵列）：

$$80\text{ SMs} \times 2048\text{ data items/SM} = 163{,}840\text{ 个数据项并发处理}$$

- 为了获得极致的延迟隐藏能力，需要同时让 **163,840 份数据**在芯片上处于并发处理状态！
- **存储子系统配置**：
  - 片上共享 **L2 缓存**：**6 MB**（注意相较于如此庞大的算力，缓存显得相对“娇小”——GPU 选择把更多晶体管花在 ALU 和海量上下文寄存器上，用极度多线程而非巨型缓存来对抗延迟）；
  - 显存接口带宽：**900 GB/sec**（采用 **4096 位超宽总线接口**）；
  - 显存本体：**GPU 内存（HBM 高带宽内存），容量 16 GB**。

---

### Slide 094 · 阶段总结：高效利用现代并行处理器的三大条件

![Slide 094：迄今为止的核心故事——应用程序高效利用现代并行处理器必须满足的三大条件](/assets/slides/lec02/slide-094.jpg)

**迄今为止的故事……**（The story so far...）为了高效利用现代并行处理器，一个应用程序必须满足以下**三个条件**：
1. **具备充足的并行工作量，以填满所有可用的执行单元**（跨众多处理器核心，以及每个核心内部众多执行单元）；
2. **成组的并行工作项必须需要执行相同的指令序列**（以高效利用 **SIMD** 执行单元，保持控制流一致性）；
3. **暴露出比处理器物理 ALU 总数更多的并行工作量**（以支持工作项之间的时间交错切换，从而**隐藏内存访问停顿**）。

---

### Slide 095 · 给同学们的术语掌握清单

![Slide 095：建议同学们务必掌握的 7 个本讲核心体系结构术语](/assets/slides/lec02/slide-095.jpg)

**给同学们的建议：务必熟练掌握以下核心术语**（Suggestion to students: know these terms）：
- **指令流**（Instruction stream）
- **多核处理器**（Multi-core processor）
- **SIMD 执行**（SIMD execution）
- **一致控制流**（Coherent control flow）
- **硬件多线程**（Hardware multi-threading）
  - **交错多线程**（Interleaved multi-threading）
  - **同时多线程**（Simultaneous multi-threading）

---

## 七、全课架构串联复盘与终极思考实验（Slides 096–108）

### Slide 096 · 附赠复盘导言：把所有架构拼图严丝合缝拼在一起

![Slide 096：附赠复盘幻灯片导言——如果你看懂了接下来这组演进图，就彻底掌握了第 2 讲](/assets/slides/lec02/slide-096.jpg)

**复习（REVIEW）——一切如何融会贯通**（HOW IT ALL FITS TOGETHER）：串联**超标量执行**（superscalar execution）、**SIMD 执行**（SIMD execution）、**多核执行**（multi-core execution）与**硬件多线程**（hardware multi-threading）。
- **附赠幻灯片说明**（Bonus slides）：**如果你真正理解了接下来的这一组演进序列，你就彻底吃透了第 2 讲的全部精髓！**（If you understand this sequence you understand lecture 2）。

---

### Slide 097 · 复盘第 1 步：源码编译为标量指令流

![Slide 097：复盘序列 1——C 语言 sinx 源代码经编译器生成标量汇编指令流](/assets/slides/lec02/slide-097.jpg)

**在简单处理器上运行代码**（Running code on a simple processor）：一切从 C 程序源代码（`sinx`）出发，经由 `compiler` 编译为标量汇编指令流（注意此处前 4 条指令调整为存在一定指令级并行的教学示例）：

```asm
ld   r0, addr[r1]
mul  r1, r0, r0
add  r2, r0, r0
mul  r3, r1, r2
...
st   addr[r2], r0
```

其中第 2 条 `mul r1, r0, r0` 与第 3 条 `add r2, r0, r0` 都只读取 `r0` 而写入不同目标寄存器，彼此独立，为后续演进埋下伏笔。

---

### Slide 098 · 复盘第 2 步：单核单线程顺序标量处理器

![Slide 098：复盘序列 2——单核单线程极简处理器，每时钟周期执行 1 条标量指令](/assets/slides/lec02/slide-098.jpg)

**在简单处理器上运行代码**：
- **架构规格**：**单核处理器、单线程核心**，每时钟周期只能运行**一条标量指令**（Single core processor, single-threaded core. Can run one scalar instruction per clock）。
- **图示细节**：核心内含 `Data Cache`、`Fetch/Decode`、单个标量 `ALU (Execution unit)` 与 1 份 `Execution Context (HW thread)`（包含 `PC` 与 `R0`–`R7`）；左侧指令流中，橙色箭头当前只高亮第 1 条 `ld r0, addr[r1]`。

---

### Slide 099 · 复盘第 3 步：加入双发射超标量能力

![Slide 099：复盘序列 3——两路超标量核心，单周期从单条指令流同时发射 2 条独立标量指令](/assets/slides/lec02/slide-099.jpg)

**超标量核心**（Superscalar core）：
- **架构规格**：单核、单线程核心，升级为**两路超标量核心**——核内新增 `instruction selection` 调度逻辑、2 套 `Fetch/Decode` 与 2 个标量 `ALU`，每周期最多可从**同一条指令流（单个硬件线程）**中同时运行**两条互不依赖的标量指令**。
- **图示细节**：左侧指令流中橙色箭头同时高亮了 `mul r1, r0, r0` 与 `add r2, r0, r0` 两条独立指令，它们在同一个周期分别进入两个 ALU 并行执行。

---

### Slide 100 · 复盘第 4 步：单核单线程 8 宽 SIMD 向量处理器

![Slide 100：复盘序列 4——单核单线程 8 宽 SIMD 处理器，使用向量寄存器 V0 到 V7 执行向量指令流](/assets/slides/lec02/slide-100.jpg)

**SIMD 执行能力**（SIMD execution capability）：
- **架构规格**：单核、单线程核心，但执行单元扩展为 **8 宽向量 ALU**（`8-wide vector ALU`），寄存器上下文升级为向量寄存器 `V0`–`V7` 与 `PC`。每周期可从一条（包含向量指令的）指令流中运行 **1 条 8 宽 SIMD 向量指令**。
- **左侧向量指令流**（图中高亮第 2 条 `vector_mul v1, v0, v0`）：

```asm
vector_ld   v0, vector_addr[r1]
vector_mul  v1, v0, v0
vector_add  v2, v0, v0
vector_mul  v3, v1, v2
...
vector_st   addr[r2], v0
```

---

### Slide 101 · 复盘第 5 步：异构超标量核心（标量 + SIMD 混合双发射）

![Slide 101：复盘序列 5——异构双发射超标量核心，单周期可同时执行 1 条标量指令与 1 条 8 宽向量指令](/assets/slides/lec02/slide-101.jpg)

**异构超标量（标量 + SIMD）**（Heterogeneous superscalar (scalar + SIMD)）：
- **架构规格**：单核、单线程、**两路超标量核心**——核内配置 1 个**标量 ALU** + 1 组 **8 宽向量 ALU**，寄存器上下文同时包含标量寄存器 `R0`–`R3`、向量寄存器 `V0`–`V3` 与 `PC`。
- **执行能力**：每时钟周期最多从同一条指令流中运行 **2 条独立指令，前提是一条为标量指令、另一条为向量指令**（provided one is scalar and the other is vector）。
- **图示细节**：左侧指令流中橙色箭头同时高亮了向量指令 `vector_mul v1, v0, v0` 与标量指令 `add r2, r1, r0`，二者分别派发给向量 ALU 与标量 ALU 同周期并行执行。

---

### Slide 102 · 复盘第 6 步：多线程标量核心（时间交错执行）

![Slide 102：复盘序列 6——单核双硬件线程标量核心，两个上下文运行不同指令流并在时间上交错执行](/assets/slides/lec02/slide-102.jpg)

**多线程核心**（Multi-threaded core）：
- **架构规格**：单核、**多线程核心（2 个硬件线程）**——保留 1 套 `Fetch/Decode` 和 1 个标量 `ALU`，但在核心内复制出 `Execution Context 0` 与 `Execution Context 1` 两份硬件上下文（各自独立拥有 `PC` 与 `R0`–`R7`）。每周期可从**其中一个**指令流（硬件线程）运行 1 条标量指令。
- **图示细节**：
  - `Instruction stream 0`（橙色激活箭头指向 `mul r1, r0, r0`）与 `Instruction stream 1`（灰色暂停 `PC` 箭头停在 `add r2, r1, r0`）执行的是完全不同的指令序列，且处于不同的执行进度位置；
  - **关键说明**：各硬件线程可以运行完全不同的指令流（并处在指令流中的不同位置），硬件线程的执行在**时间上交错进行**（Execution of hardware threads is interleaved in time）。

---

### Slide 103 · 复盘第 7 步：多线程 + 异构超标量核心（单线程内双发射 + 线程间交错）

![Slide 103：复盘序列 7——2 线程异构超标量核心，当前周期从线程 0 内部同时发射一条向量指令与一条标量指令](/assets/slides/lec02/slide-103.jpg)

**多线程超标量核心**（Multi-threaded, superscalar core）：
- **架构规格**：单核、**2 线程**、**两路异构超标量核心**（1 个标量 ALU + 1 组 8 宽向量 ALU，每线程上下文均含 `R0`–`R3`、`V0`–`V3` 与 `PC`）。
- **本页特定调度策略**：本页定义该核心在每个周期最多从**单个指令流**中运行 2 条独立指令（一条标量、一条向量）\*，而两个硬件线程之间仍按时间交错切换。
- **图示细节**：当前周期核心选中 `Instruction stream 0`（橙色箭头），并从中同时挑出 `vector_mul v1, v0, v0`（第 2 行）与 `mul r2, r1, r1`（第 4 行，跨越了中间存在依赖的 `vector_add`！）在标量与向量 ALU 上同周期发射；而 `Instruction stream 1` 呈灰色暂停等待（注：原图指令流 1 末行 `rect addr[r2], v0` 为 `vector_st` 的拼写笔误）。
- **底部脚注（\*）**：限制只能从单个线程取两条指令只是本页人为设定的示例规则；另一种“指令选择”逻辑可以**同时从两个不同线程各抽一条指令**执行——请看下一页！

---

### Slide 104 · 复盘第 8 步：4 线程 SMT + 交错多线程异构超标量核心

![Slide 104：复盘序列 8——4 线程同时多线程（SMT）+ 异构超标量核心，同周期从线程 0 取向量指令、从线程 3 取标量指令](/assets/slides/lec02/slide-104.jpg)

**多线程超标量核心（融合了多硬件线程的时间交错执行与同时执行）**（Multi-threaded, superscalar core (that combines interleaved and simultaneous execution of multiple hardware threads)）：
- **架构规格**：单核、**4 线程**（`Execution Context 0` 至 `3`）、**两路异构超标量核心**——每时钟周期可从**任意线程**（from *any of the threads*）中挑选最多 2 条独立指令同时运行，只要一条是标量、另一条是向量！
- **图示细节**：左侧 4 条指令流中，当前周期核心**同时**激活了两个不同线程的指令——从 `Instruction stream 0` 取出向量指令 `vector_mul v1, v0, v0`（橙色箭头）送入 8 宽向量 ALU，同时从 `Instruction stream 3` 取出标量指令 `mul r2, r1, r1`（橙色箭头）送入标量 ALU，而 `Instruction stream 1` 与 `2` 暂时处于灰色等待状态。
- **核心特征**：硬件线程的执行既可以在时间上交错，也可以在同一时钟周期内**真正同时执行**（instructions from different threads may be running simultaneously——即 SMT 同时多线程）。

---

### Slide 105 · 复盘第 9 步：双核 × 4 线程 × 异构超标量完整多核芯片

![Slide 105：复盘序列 9——双核芯片（每核 4 线程、两路异构超标量）+ 共享数据缓存，全芯片并发承载 8 条指令流](/assets/slides/lec02/slide-105.jpg)

**多核 + 多线程 + 超标量核心**（Multi-core, with multi-threaded, superscalar cores）：
- **架构规格**：**双核处理器**（`Core 0` 与 `Core 1`），每个核心均支持 **4 个硬件线程**（全芯片共 `Execution Context 0` 至 `7` 共 8 个硬件线程上下文），且每个核心均为两路异构超标量（每核每周期可从所属任意线程同时发射 1 条标量指令 + 1 条 8 宽向量指令）。两核上方通过一层**共享数据缓存**（`Shared Data Cache`）连接至主存 `Memory`。
- **图示执行快照**：底部 8 条指令流（`Instr stream 0`–`7`）中：
  - `Core 0` 当前同时发射 `Instr stream 0` 的向量指令与 `Instr stream 3` 的标量指令（跨线程 SMT）；
  - `Core 1` 当前从 `Instr stream 6` 内部同时发射 1 条向量指令与 1 条标量指令（同线程超标量）。
- 至此，**多核 + 超标量 + SIMD + 交错/同时多线程 + 共享缓存层次**五大现代处理器基石全部汇聚于一图！

---

### Slide 106 · 对照真实 CPU：Intel Skylake / Kaby Lake 核心（含 FMA 标注）

![Slide 106：再次对照真实 Intel Skylake/Kaby Lake 核心微架构——标出 FMA 融合乘加单元 MUL+ADD 与 FP ADD+MUL](/assets/slides/lec02/slide-106.jpg)

**实例：Intel Skylake / Kaby Lake 核心**（与 Slide 090 遥相呼应，将前面抽象搭建出的架构模型映射回真实商用 CPU）：
- 具备 2 个硬件线程上下文（`Execution Context 0`、`1`）、私有 `L1` / `L2 Data Cache`、`instruction selection` 与 6 路 `Fetch/Decode`；
- 与 Slide 090 相比，本页在标量与向量 ALU 下方明确标注了**融合乘加**（FMA）能力——2 个标量浮点 ALU 标为 `FP ADD+MUL`，前 2 组 8 宽向量 ALU 标为 `MUL+ADD`，第 3 组标为 `ADD`（每周期仍可最多发射 4 条独立标量指令与 3 条 8 宽向量指令，含最多 2 条向量乘或 3 条向量加；脚注同样注明未画出 LD/ST 单元）。

---

### Slide 107 · 对照真实 GPU：SIMT（单指令多线程）与分支发散

![Slide 107：GPU SIMT 执行模型——8 个标量硬件线程映射到 8 宽向量 ALU，线程 6 因指令发散被屏蔽](/assets/slides/lec02/slide-107.jpg)

**GPU “SIMT”（Single Instruction, Multiple Thread，单指令多线程）**：
- 许多现代 GPU 所执行的硬件线程，其指令流中**只包含标量指令**（run instruction streams with only *scalar instructions*）。
- GPU 核心在运行期自动检测有哪些不同的硬件线程正在执行同一条指令，并利用核心内的 **SIMD ALU** 将最多 SIMD 宽度个硬件线程打包成一次同时执行（右侧核心含 1 套 `Fetch/Decode`、1 组 8 宽向量 ALU 以及 `Execution Context 0` 至 `7` 共 8 套硬件线程上下文）。
- **分支发散图示剖析**：
  - 观察左侧 8 条指令流：`Instr stream 0, 1, 2, 3, 4, 5, 7` 的橙色 `PC` 箭头全都整齐停在同一条指令 `mul r1, r0, r0` 上；
  - 唯独 `Instr stream 6` 的 `PC` 箭头指向了下方另一条指令 `add r4, r1, r2`（红色箭头标注为 **divergent execution**，发散执行）。
  - **硬件处理方式**：在此周期内，**`ALU 6` 会被“屏蔽关闭”（masked off）**，因为线程 6 当前并未执行与其他硬件线程相同的指令；其余 7 个 ALU 则同步执行 `mul r1, r0, r0`。

---

### Slide 108 · 终极思考实验：操作系统如何映射软件线程到硬件执行上下文

![Slide 108：终极思考实验——双核 × 2 上下文/核处理器上的软件线程映射与超额订阅调度问题](/assets/slides/lec02/slide-108.jpg)

**思考实验**（Thought experiment）：假设你编写了一个启动 **2 个线程**（*two* threads）的应用程序，运行在右下方所示的处理器上：
- **处理器规格**：**2 个物理核心**，每核 **2 个执行上下文**（全芯片共 4 个硬件执行上下文），每核每周期最多执行 2 条指令（注：原幻灯片英文漏印了数字 "two"，写为 `up to instructions per clock`，从图示每核 2 套 `Fetch/Decode` + 1 个标量 `Exec 1` + 1 组 8 宽 `SIMD Exec 2` 可确认为每周期最多 2 条指令），其中一条为 8 宽 SIMD 指令。

依次思考以下三个打通软硬件边界的核心系统问题：

1. **问题 1**：“谁”负责将应用程序的线程映射到处理器的硬件线程执行上下文？（"who" is responsible for mapping the applications's threads to the processor's thread execution contexts?）
   - **讲义答案**：**操作系统**（Answer: **the operating system**）。
2. **问题 2**：如果你正在实现该操作系统，你会如何把这 2 个软件线程分配到这 4 个硬件执行上下文上？（If you were implementing the OS, how would to assign the two threads to the four execution contexts?）
   - **工程解析**：应当将 2 个线程**分散映射到两个不同的物理核心上**（例如 Core 0 放 1 个，Core 1 放 1 个），而不是把两个线程塞进同一个核心的 2 个上下文中。这样每个线程都能独占一整个物理核心的全部前端取指/译码带宽、`Exec 1` 与 8 宽 `SIMD Exec 2` 算力以及私有缓存，彻底避免核内资源争抢，实现真正的双核峰值吞吐。
3. **问题 3**：如果你的 C 程序启动了 **5 个线程**，你又该如何将它们分配到这 4 个硬件执行上下文上？（How would you assign threads to execution contexts if your C program spawned *five* threads?）
   - **工程解析**：此时软件线程数（5）超过了芯片物理硬件上下文总数（4），出现**超额订阅**（oversubscription）。操作系统调度器必须借助**时间片轮转与上下文切换**（time-slicing & context switching），将 5 个软件线程分时复用到 4 个硬件上下文上运行——定期暂停某个正在运行的线程、将其寄存器上下文保存到主存，再把处于就绪队列中的第 5 个线程的寄存器状态加载进空闲出来的硬件上下文中继续执行（注意：操作系统级软件上下文切换开销远大于硬件线程之间的零周期切换）。
