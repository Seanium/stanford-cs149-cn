本精学详解版针对 **Stanford CS149 书面作业 4（WA4）（缓存一致性（MSI）、LL/SC、内存模型与细粒度并发数据结构）** 提供**全题逐问完整解答、数学推导展开、硬件微架构时序证明、参考伪代码与考场高频陷阱剖析**。所有题目均对应原版 PDF 的正式计分题与练习题（原题题干见 **[讲义精译版](../../written4/)**），建议先独立推演再展开可折叠解析核对。

---

## 书面作业 4（WA4）全题详解：缓存一致性（MSI）、LL/SC、内存模型与细粒度并发数据结构

<div class="callout" markdown="1">
<strong>WA4 核心工程铁律与考场避坑清单</strong>
<ol>
<li><strong>MSI 协议与 <code>CAS</code> 隐式写语义</strong>：在写失效一致性协议下，<strong>无论 <code>CAS</code> 比较成功还是失败，硬件都将其视为一次写操作（<code>PrWr</code>）</strong>，触发 <code>BusRdX</code> 抢占 <code>M</code> 状态并失效其他所有核的副本。因此在高争用下必须先做只读检测（TTAS / Test-before-CAS）；而在极低争用下，直接 <code>CAS</code>（TAS）反而少了一次从 <code>I→S→M</code> 的两跳总线升级。</li>
<li><strong>弱内存一致性（Relaxed Ordering）破局三步法</strong>：看到允许 <code>W→W</code> 和 <code>R→W</code> 重排的题目，立即写出两线程的底层 <code>Load/Store</code> 序列，检查：(a) 写者是否把临界区内的 <code>STORE x</code> 重排到了 <code>STORE l = 0</code>（释放锁）之后；(b) 读者是否把临界区内的 <code>LOAD x</code> 提前重排到了 <code>CAS(&amp;l, 0, 1)</code>（获取锁）之前。二者之一就会彻底击穿互斥语义！</li>
<li><strong>消除死锁与悬空指针的黄金准则</strong>：
  <ul>
  <li><strong>多把锁同时持有</strong>（图邻居、哈希双桶、相邻像素）：必须确立<strong>严格全局加锁全序（Global Lock Ordering）</strong>，且显式处理<strong>同一把锁重复加锁（自死锁，如 <code>idx1 == idx2</code>）</strong>；</li>
  <li><strong>链式遍历（Hand-over-Hand）</strong>：只能单向推进；绝对禁止先解锁当前节点/边再锁下一节点/边（否则会产生悬空指针 / 节点丢失）。</li>
  </ul>
</li>
</ol>
</div>

{% details WA4 Problem 1 完整推导：MSI 缓存一致性状态追踪表（9 行逐行解析） %}
每行依据 MSI 状态机（见下方 Problem 2B 原图）精确推导：

| # | 操作 | 触发总线事务与远端动作 | P0 X 状态 | P1 X 状态 | P0 Y 状态 | P1 Y 状态 |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `P0 LOAD X` | P0 `I→S` (`BusRd`) | `S [MISS]` | `I` | `I` | `I` |
| 2 | `P0 LOAD Y` | P0 `I→S` (`BusRd`) | `S` | `I` | `S [MISS]` | `I` |
| 3 | `P1 LOAD Y` | P1 `I→S` (`BusRd`) | `S` | `I` | `S` | `S [MISS]` |
| 4 | `P1 LOAD Y` | P1 命中 `S→S`（无总线事务） | `S` | `I` | `S` | **`S [HIT]`** |
| 5 | `P1 STORE Y` | P1 `S→M` (`BusRdX`)，P0 嗅探 `BusRdX` 失效 `S→I` | `S` | `I` | **`I`** | **`M [MISS]`** |
| 6 | `P0 STORE Y` | P0 `I→M` (`BusRdX`)，P1 嗅探 `BusRdX` 触发 `BusWB` 并 `M→I` | `S` | `I` | **`M [MISS]`** | **`I`** |
| 7 | `P0 LOAD X` | P0 命中 `S→S`（无总线事务） | **`S [HIT]`** | `I` | `M` | `I` |
| 8 | `P1 STORE X` | P1 `I→M` (`BusRdX`)，P0 嗅探 `BusRdX` 失效 `S→I` | **`I`** | **`M [MISS]`** | `M` | `I` |
| 9 | `P0 LOAD X` | P0 `I→S` (`BusRd`)，P1 嗅探 `BusRd` 触发 `BusWB` 并 `M→S` | **`S [MISS]`** | **`S`** | `M` | `I` |

（注意第 5 行：`S → M` 在 MSI 协议中是一次写权限未命中 / Upgrade Miss，必须发出 `BusRdX` 使其他核的 `S` 副本失效。）
{% enddetails %}

{% details WA4 Problem 2（A–B）完整推导：LL-SC 读写锁 vs MSI 协议 & 三处理器总线追踪表 %}
![书面作业 4 Problem 2B 官方原图：三处理器并发执行 read_unlock（LL/SC）的 MSI 总线事务追踪表与 MSI 协议状态机图](/assets/images/written_s04.png)

**A. 读写锁 vs 写失效缓存一致性协议（MSI）的本质区别及两大难点**
- **本质区别（被动等待 vs 主动驱逐失效）**：
  - 在软件**读写锁**中，写者必须**被动阻塞等待**（`while (l->num_readers > 0);`）直到所有现有读者**主动调用 `read_unlock` 释放读锁**后才能获得写权限；
  - 在**基于失效的缓存一致性协议（MSI）**中，写者通过广播 `BusRdX` **主动强制失效（抢占驱逐）**所有其他核上的共享读副本（`S → I`），无需等待读者主动“释放”缓存行，且协议无需显式记录当前读者数量。
- **为何难以用读写锁风格实现硬件缓存一致性（任选两条核心理由）**：
  1. **硬件无法得知“读者何时完成读取”**：普通 CPU `LOAD` 指令没有配对的 `unlock_read` 指令，硬件不知道核心上的程序是否还会继续读该缓存行，若写者被动等待读者主动释放，写者可能**无限期饥饿甚至死锁**；
  2. **巨大的硬件元数据与序列化开销**：每个 64 B 缓存行都需要额外维护全局 `num_readers` 计数器和 `is_write_locked` 标志，每次读缓存都要修改全局计数（把原本纯本地命中的 `PrRd` 变成了高争用的全局原子写），彻底摧毁读共享的可扩展性；
  3. **多缓存行交错访问极易死锁**：若同时持有多条缓存行的读锁又申请写锁，硬件级循环等待会直接锁死整个处理器。

**B. 三处理器并发 `read_unlock`（LL/SC）完整总线追踪表**

核心机制：
- `LL` 对应读操作（`PrRd`），同时在本地建立地址监视链接（Link Register）；多个核心同时执行 `BusRd` 是兼容的，可同周期完成。
- `SC` 对应条件写操作（`PrWr`），在 `S` 状态下申请 `BusRdX`；多个核心同时申请 `BusRdX` 会发生总线冲突，**编号最小的核心胜出**，将其 `BusRdX` 放到总线上并成功转入 `M`；其余落败核心嗅探到该 `BusRdX` 后缓存行失效（`S → I`），本地 LL 链接被打断，其 `SC` 返回 `false`（必须重跑循环再次执行 `LL`）。

| P0 | P1 | P2 | Bus transactions（总线事务） | Cache States（缓存状态） | Data comes from（数据来源） |
| :-: | :-: | :-: | :--- | :--- | :--- |
| `LL` | `LL` | `LL` | `P0:BusRd, P1:BusRd, P2:BusRd` | `P0:S, P1:S, P2:S` | Memory |
| `SC` | `SC` | `SC` | **`P0:BusRdX`**（冲突，P0 编号最小胜出；P1/P2 的 SC 失败） | **`P0:M, P1:I, P2:I`** | **P0 Cache**（无数据传输，仅权限升级 `S→M`） |
| | `LL` | `LL` | **`P1:BusRd, P2:BusRd, P0:BusWB`**（P0 嗅探 `BusRd` 回写脏行） | **`P0:S, P1:S, P2:S`** | **P0 Cache**（通过 `BusWB` 供给） |
| | `SC` | `SC` | **`P1:BusRdX`**（冲突，P1 胜出；P2 的 SC 失败，P0/P2 失效） | **`P0:I, P1:M, P2:I`** | **P1 Cache**（仅权限升级 `S→M`） |
| | | `LL` | **`P2:BusRd, P1:BusWB`**（P1 嗅探 `BusRd` 回写脏行） | **`P0:I, P1:S, P2:S`** | **P1 Cache**（通过 `BusWB` 供给） |
| | | `SC` | **`P2:BusRdX`**（P2 升级成功，P1 失效） | **`P0:I, P1:I, P2:M`** | **P2 Cache**（仅权限升级 `S→M`） |
{% enddetails %}

{% details WA4 Problem 3（A–B）完整推导：MSI 下的 CAS 锁所有权分离 & 弱内存序破坏互斥 %}
**A. 为何持锁线程所在核心未必持有锁缓存行的 `M` 状态？**
- 当核心 A 上的线程通过 `CAS(lock, 0, 1)` 成功获取锁（将 `*lock` 从 0 改为 1）时，核心 A 的缓存行处于 **`M` 状态**，随后线程进入临界区执行用户代码（不再访问 `lock`）。
- 与此同时，其他核心（如核心 B、核心 C）上的等待线程仍在自旋循环中反复调用 `CAS(lock, 0, 1)`！
- **关键点**：从 MSI 一致性协议的角度看，**每一次 `CAS`（哪怕比较失败、写回原值 `1`）都是一次写操作（`PrWr`）**！核心 B 执行失败的 `CAS` 时会向总线发出 **`BusRdX`**，强迫核心 A 将锁缓存行回写（`BusWB`）并**失效（`M → I`）**，而核心 B 接管该缓存行的 **`M` 状态**！
- 因此，锁的逻辑持有者仍是核心 A 上的线程，但锁缓存行的硬件 `M` 状态已被正在自旋失败的等待核心抢走（并在所有自旋核心之间疯狂乒乓跳转）！

**B. 放松 `Write-After-Write` 与 `Read-After-Write` 后，为何线程 2 进入临界区可能读到 `x == 0`？**
两个机制（任一单独发生或共同发生）均可导致线程 2 看到 `x == 0`：
1. **线程 1 的 `W → W` 重排（写释放锁越过写共享数据）**：
   - 线程 1 临界区末尾的两条写操作为：`STORE x = 1`（写 1）随后 `STORE l = 0`（写 2，即 `unlock`）。
   - 由于系统放松了**写后写（W→W）**内存序，`STORE l = 0` 可以比 `STORE x = 1` **更早对其他处理器全局可见**！
   - 线程 2 看到 `l == 0`，立即通过 `CAS(&l, 0, 1)` 成功拿到锁进入临界区并执行 `LOAD x`，此时线程 1 的 `STORE x = 1` 尚未刷新出写缓冲区（Store Buffer）或尚未完成对线程 2 的失效，于是线程 2 读到旧值 **`x == 0`**！
2. **线程 2 的 `R → W` 重排（读共享数据越过获取锁的写操作）**：
   - 线程 2 依次执行：`CAS(&l, 0, 1)`（在一致性协议中为 **Write** 操作）随后 `LOAD x`（**Read** 操作）。
   - 由于系统放松了**写后读（R→W，即后方的 Read 可重排到前方的 Write 之前执行）**，线程 2 可以**提前投机执行 `LOAD x`**（在线程 1 完成 `x = 1` 甚至释放锁之前就读入了 `x == 0`），然后再执行 `CAS(&l, 0, 1)` 成功获取锁，导致线程 2 在临界区内使用的是早已读入的陈旧值 **`x == 0`**！
- **工程启示**：这正是锁的 `lock()` 必须包含 **Acquire 内存屏障**、`unlock()` 必须包含 **Release 内存屏障**的根本原因！
{% enddetails %}

{% details WA4 Problem 4（A–D）完整推导：无锁双向链表交错破坏、交替锁死锁与非回退 `trylock` 修复 %}
初始链表：`0 <-> 10 <-> 25 <-> 30 <-> 75`。

**A. `insert_head(8)` 与 `insert_tail(27)`（无锁）：是否对所有交错都正确？**
- **正确（Yes）！**
- 证明：线程 1 将 `8` 插入在 `0` 与 `10` 之间，仅修改 `0->next` 与 `10->prev`；线程 2 将 `27` 插入在 `25` 与 `30` 之间，仅修改 `25->next` 与 `30->prev`。
  - 线程 1 的遍历路径仅涉及 `0 -> 10`，根本不会触及 `25` 和 `30`；
  - 线程 2 的遍历路径仅涉及 `75 -> 30 -> 25`，根本不会触及 `0` 和 `10`！
  - 两个线程读写的节点集合**完全不相交**，因此无论指令如何交错，结果永远正确。

**B. `insert_head(27)` 与 `insert_tail(26)`（无锁）：是否对所有交错都正确？**
- **错误（No）！** 两线程同时试图在**同一个区间 `(25, 30)`** 内插入新节点，存在严重数据竞争！
- **一种典型错误交错**：
  1. T1（插 `27`）定位到 `cur = 25, cur->next = 30`，执行 `27->next = 30; 27->prev = 25;`；
  2. T2（插 `26`）从尾部定位到 `cur = 30, cur->prev = 25`，完整执行完插入：`26->prev = 25; 26->next = 30; 25->next = 26; 30->prev = 26;`（此时链表为 `25 <-> 26 <-> 30`）；
  3. T1 恢复执行最后两行：`30->prev = 27; 25->next = 27;`！
- **破坏后的链表结构（节点 `26` 彻底丢失 / 悬空）**：
  - 正向：`0 -> 10 -> 25 -> 27 -> 30 -> 75`（`26` 被覆写丢弃！）；
  - 或者若 T1/T2 交替覆写 `25->next` 与 `30->prev`，甚至出现**前后指针不一致的分裂链表**：正向 `25 -> 27 -> 30`，但反向 `30 -> 26 -> 25`！

**C. 1-2-1 交替持锁（Hand-over-Hand）在 `insert_head(27)` 与 `insert_tail(26)` 时的问题**
- **发生经典死锁（Deadlock）！**
- **死锁持锁状态**：
  - 线程 1（从头向右推进）已经持有节点 **`25` 的锁**，并阻塞等待获取节点 **`30` 的锁**；
  - 线程 2（从尾向左推进）已经持有节点 **`30` 的锁**，并阻塞等待获取节点 **`25` 的锁**！
  - 二者形成**循环等待（Circular Wait）**，永久卡死。

**D. 使用 `trylock` 解决死锁的 `insert_head`（无需回退重头遍历）**
- **核心思路**：正向遍历推进时，线程 1 持有 `cur` 的锁，尝试用 `trylock(cur->next)` 获取下一节点的锁：
  - 若 `trylock` **成功**：按常规检查是否应在 `cur` 与 `next` 之间插入（若满足则插入并释放两把锁返回；否则释放 `cur` 的锁，步进 `cur = next` 继续）；
  - 若 `trylock` **失败**（说明 `insert_tail` 迎面撞上了！）：**立即释放 `cur` 的锁**以打破循环等待！但**保留当前局部指针 `cur`**（不回到 `head`！因为题设**没有删除操作**，节点 `cur` 永不消失，且由于 `cur->value < value`，正确插入位置一定仍在 `cur` 之后！）；
  - 随后重新调用 `lock(cur)`（等待对方安全通过 `cur` 后），**重新读取 `cur->next`**（因为未持锁期间对方可能在 `cur` 后面插入了新节点，比如插了 `26`！），再继续从 `cur` 向后检查与推进！

```cpp
void insert_head(Node* head, int value) {
    Node* n = new Node;
    n->value = value;
    Node* cur = head;
    lock(&cur->lock);
    while (true) {
        Node* next = cur->next; // 每次必须重新读取 cur->next（可能已被 T2 更新）
        if (!trylock(&next->lock)) {
            unlock(&cur->lock); // 释放 cur 打破死锁，不回退到 head！
            // （可选：短暂停顿后）重新锁住同一个 cur（无删除，cur 永远有效且 cur->value < value）
            lock(&cur->lock);
            continue;
        }
        // 现同时持有 cur 与 next 两把锁
        if (value <= next->value) {
            n->next = next;
            n->prev = cur;
            next->prev = n;
            cur->next = n;
            unlock(&next->lock);
            unlock(&cur->lock);
            return;
        } else {
            unlock(&cur->lock);
            cur = next; // 保持持有 next 的锁，继续前进
        }
    }
}
```
{% enddetails %}

{% details WA4 Practice Problem 1–6 完整解答（MSI 续表、伪共享精确周期、Bad Bunny/Kayvon 投票、ISPC MSI、无活锁链表） %}
- **Practice Problem 1（MSI 状态表后 5 行）**：
  - Row 5 (`P1 LOAD Y`): `I`, `M`, `I`, **`M [HIT]`**
  - Row 6 (`P1 STORE Y`): `I`, `M`, `I`, **`M [HIT]`**
  - Row 7 (`P1 LOAD Y`): `I`, `M`, `I`, **`M [HIT]`**
  - Row 8 (`P0 STORE X`): **`M [MISS]`** (`BusRdX` 触发 P1 `BusWB` + `M→I`), **`I`**, `I`, `M`
  - Row 9 (`P0 STORE Y`): `M`, `I`, **`M [MISS]`** (`BusRdX` 触发 P1 `BusWB` + `M→I`), **`I`**
- **Practice Problem 2（Angry Students 伪共享）**：
  - **A**：`Student` 结构体大小 8 字节，一条 64 字节缓存行打包了 **8 个连续学生的 `position` 与 `angriness`**！线程 0 写 `position`、线程 1 写 `angriness` 频繁命中同一条 64 B 缓存行，触发严重的**伪共享（False Sharing）**与 MSI 缓存行来回失效回写（Ping-Pong）。
  - **B（两种低内存开销修复方案）**：
    1. **AoS 转 SoA（Structure of Arrays）**：拆成两个独立数组 `float positions[N]; float angriness[N];`（零额外内存开销，彻底隔离两线程写的缓存行）；
    2. **按学生索引分块划分线程（Blocked by `i`）**：Thread 0 更新 `students[0 .. N/2 - 1]` 的 `position` 和 `angriness`，Thread 1 更新 `students[N/2 .. N - 1]` 的 `position` 和 `angriness`（且缓存局部性更好！）。
- **Practice Problem 3（Bad Bunny & Olivia 粉丝投票 + Prof. Kayvon 幻灯片投票）**：
  - **A**：**Olivia 是正确的！** 当 `NUM_SONGS = 8` 时，`partial_counts[0][0..7]` 仅占 $8 \times 4 = \mathbf{32\text{ 字节}}$，因此 `partial_counts[0]` 与 `partial_counts[1]` **挤在完全同一条 64 字节缓存行内**！双核在 $10^7$ 次投票循环中对同一条缓存行产生极端**伪共享**！将 `NUM_SONGS` 改为 **16** 后，`partial_counts[0][0..15]` 恰好占满整整 **64 字节**，`partial_counts[1]` 自动对齐到**下一条独立的 64 字节缓存行**，伪共享彻底消失，立刻获得近 $2\times$ 线性加速！
  - **B（Prof. Kayvon：`NUM_SLIDES = 2000`，`N = 5000`）**：
    - 诊断：当 `NUM_SLIDES = 2000`、`N = 5000` 时，每个线程统计阶段仅跑 $2500$ 次循环，而 `barrier()` 之后由 Thread 0 **独自串行**归约 `2000` 个桶（占总工作量近一半！），受 Amdahl 定律串行段拖累无法扩展！
    - 修复：**把 `barrier()` 之后的归约循环也平分给两个线程并行执行**（Thread 0 汇总 `0 .. NUM_SLIDES/2 - 1`，Thread 1 汇总 `NUM_SLIDES/2 .. NUM_SLIDES - 1`；确保 `NUM_SLIDES/2` 为 16 的倍数以免 `counts` 边界伪共享）：

```cpp
// Thread 0:
for (int i = 0; i < N / 2; i++)
    if (votes[i] < NUM_SLIDES) partial_counts[0][votes[i]]++;
barrier();
for (int i = 0; i < NUM_SLIDES / 2; i++)
    counts[i] = partial_counts[0][i] + partial_counts[1][i];

// Thread 1:
for (int i = N / 2; i < N; i++)
    if (votes[i] < NUM_SLIDES) partial_counts[1][votes[i]]++;
barrier();
for (int i = NUM_SLIDES / 2; i < NUM_SLIDES; i++)
    counts[i] = partial_counts[0][i] + partial_counts[1][i];
```
- **Practice Problem 4（`(*counter)++` 在 4 B vs 8 B 缓存行下的 MSI 精确周期核算）**：
  - **A（4 B 缓存行——无伪共享）**：`counter[0]` 与 `counter[1]` 位于不同缓存行。
    - Iter 0：`PrRd` (`I→S`, `BusRd`, $1+10=11$ cyc) + `PrWr` (`S→M`, `BusRdX`, $1+10=11$ cyc) $= 22$ cyc；
    - Iter $1 \dots \text{NUM\_ITERS}-1$：`PrRd` (`M→M`, 1 cyc) + `PrWr` (`M→M`, 1 cyc) $= 2$ cyc/轮；
    - 单线程总周期 $= 22 + 2(\text{NUM\_ITERS} - 1) = \mathbf{2 \cdot \text{NUM\_ITERS} + 20}$ 周期！
    - 转换次数（单核）：`I→S`: 1 次，`S→M`: 1 次，`M→M (PrRd)`: $\text{NUM\_ITERS}-1$ 次，`M→M (PrWr)`: $\text{NUM\_ITERS}-1$ 次。
  - **B（8 B 缓存行——每轮伪共享！）**：`counter[0]` 与 `counter[1]` 共享同一 8 B 缓存行，两核交替执行！
    - Core 0 Iter 0：`I→S` (11 cyc) + `S→M` (11 cyc) $= 22$ cyc；
    - Core 1 Iter 0：Core 0 处于 `M`！Core 1 `PrRd` (`I→S`, `BusRd` + 远端 `BusWB`, $1+10+10=21$ cyc) + `PrWr` (`S→M`, `BusRdX` 使 Core 0 `S→I`, $1+10=11$ cyc) $= \mathbf{32\text{ cyc}}$；
    - 此后两核每一轮均面对“对方在 `M`、自己在 `I`”，每轮耗 **32 周期**！
    - Core 0 总周期 $= 22 + 32(\text{NUM\_ITERS} - 1) = \mathbf{32 \cdot \text{NUM\_ITERS} - 10}$；Core 1 总周期 $= \mathbf{32 \cdot \text{NUM\_ITERS}}$（比 4 B 缓存行慢了整整 **$16\times$**！）。
    - 转换次数（以先执行的 Core 0 为例）：`I→S`: `NUM_ITERS`（1 次无 WB，其余触发远端 WB），`S→M`: `NUM_ITERS`，被动 `M→S (BusRd/BusWB)`: `NUM_ITERS`，被动 `S→I (BusRdX)`: `NUM_ITERS`。
- **Practice Problem 5（ISPC `ispc_sinx` 在 4 核 MSI 32 B 缓存行下的周期）**：
  - **A**：单个 ISPC Gang 的所有程序实例都在**同一个硬件核心的同一线程中以 SIMD 指令并行执行**，共享同一个私有 L1 缓存，不涉及跨核私有缓存通信，因此缓存一致性协议几乎不介入。
  - **B（4 核交错写入 `result[0..31]`，每条 32 B 缓存行装 8 个 `float`，共 4 条缓存行）**：
    - 每条缓存行被按顺序写入 8 次（`P0, P1, P2, P3, P0, P1, P2, P3`）：
      - 第 1 次写（`P0`）：`I→M`（`BusRdX`，无远端脏行）$= 11$ 周期；
      - 第 2–8 次写（共 7 次）：前一个核心持有 `M`！每次引发 `I→M` (`BusRdX`) + 远端 `M→I` (`BusWB`) $= 21$ 周期；
      - 每条缓存行耗时 $= 11 + 7 \times 21 = 158$ 周期；4 条缓存行共 $4 \times 158 = \mathbf{632\text{ 周期}}$！
    - 总转换次数：`I→M` 共 **32 次**（4 次无回写、28 次伴随远端回写），`M→I` 共 **28 次**。
  - **C（4 核分块写入：每核独占 1 条 32 B 缓存行，零伪共享！）**：
    - 每核第 1 次写 `I→M`（11 周期），后 7 次写全部本地命中 `M→M`（各 1 周期）！
    - 转换总次数（全部 4 核）：`I→M` **4 次**，`M→M` **28 次**（`M→I` **0 次**！）。
    - 周期数：4 核累计总工作周期 $= 4 \times (11 + 7) = \mathbf{72\text{ core-cycles}}$；若考虑总线事务串行化而本地命中并行，壁钟时间仅 **$4 \times 10\text{（4 次串行 BusRdX）} + 1 + 7 = \mathbf{48\text{ 周期}}$**（相较 632 周期提速 **$13\times$ 以上**！）。
- **Practice Problem 6（并发链表 Test 3 死锁与无活锁 `trylock` 修复）**：
  - **A**：Test 1 与 Test 2 中两个操作都从表头同向推进（单调锁序，无环），绝不死锁；**Test 3** 中 `insert_head(13)` 从左向右获取锁，而 `insert_tail(4)` 从右向左获取锁，二者在链表中部迎面相遇时各持一节点锁并互等对方节点的锁，导致**死锁（永久挂起，无法终止）**。
  - **B（避免活锁的修复方案）**：**不对称退让策略（Asymmetric Backoff）**——仅要求**反向操作 `insert_tail`** 使用 `trylock`（失败即释放当前节点锁并重试），而**所有正向操作（`insert_head` / `delete_head`）始终使用阻塞 `lock()` 永不退让**！因为正向线程拥有绝对优先权、必能不断向前推进直至完成释放锁，故绝不会出现双方互相无限退让的活锁（仅可能出现 `insert_tail` 饥饿，符合题目允许饥饿的要求）。
{% enddetails %}

{% details WA4 Practice Problem 7–11 完整解答（`atomicMin`、Taylor Swift Eras Tour、Harry Kane 点球、图与哈希表锁） %}
- **Practice Problem 7（`atomicMin2` vs `atomicMin1` 在递减 vs 递增数组上的性能对比）**：
  - **在第二种初始化 `values[i] = i`（单调递增）下，`atomicMin2` 的相对优势压倒性地更大！**
  - 原因分析：
    - 在递增数组 `values[i] = i` 中，极小值 `0` 在最初几个迭代就被写入 `globalMin`！此后**几乎 100% 的迭代都满足 `values[i] >= globalMin`（即 `new_val == old`）**！
    - `atomicMin2` 仅做只读检查 `if (new_val == old) return old;`，所有核心的 `globalMin` 缓存行永久稳定在 **`S`（Shared）状态**，全部本地只读命中、**零总线事务、零失效**！
    - `atomicMin1` 却盲目地对每一个元素都调用 `atomicCAS`（写操作！），不断发出 `BusRdX` 引发全核缓存行失效风暴与剧烈总线争用！
    - 而在递减数组 `VERY_LARGE - i` 中，`values[i]` 持续变小，频繁真正触发最小值更新，两者的 `CAS` 次数接近，优势小得多。
- **Practice Problem 8（Taylor Swift Eras Tour 四问）**：
  - **A**：**No（不会死锁）！** 每个线程每次最多只持有 **1 把像素锁**（锁住单个 `(xcur, ycur)`，加 0.1，立即解锁），不存在“持有并等待（Hold and Wait）”多把锁的条件，不可能死锁。
  - **B（极低争用下为何 `LOCK_A` TAS 优于 `LOCK_B` TTAS？）**：图像有数百万像素而只有 4 条随机线段，任意两线程撞上同一像素的概率微乎其微（**几乎零锁争用**）！在无争用且缓存行初始为 `I` 的情况下：
    - `LOCK_A` 直接发起 `CAS`（`PrWr`），仅需 **1 次总线事务**（`I → M`，一次 `BusRdX`）即拿到锁；
    - `LOCK_B` 先执行只读循环 `while (*lk != 0);`（`PrRd`），先发一次 `BusRd` 把行拉到 `S`，紧接着再执行 `CAS`（`PrWr`）发第二次总线事务 `BusRdX` 升级为 `M`！在无争用负载下多付出了整整 **1 次额外总线事务与读操作**！
  - **C**：**Yes（会死锁）！** 线段端点随机（不保证 `xstart <= xend` 或 `ystart <= yend`），线程 1 可能正从像素 $A$ 走向相邻像素 $B$（先锁 $A$ 再锁 $B$），而线程 2 恰好从 $B$ 走向 $A$（先锁 $B$ 再锁 $A$），形成循环等待死锁！
    - **修复（全局像素锁序）**：将二维坐标映射为一维线性编号 `id(x, y) = y * WIDTH + x`，每次总是先锁编号较小的像素锁、再锁编号较大的像素锁（且 `xcur,ycur` 与 `xnext,ynext` 不同，无自死锁）：

```cpp
int id1 = ycur * WIDTH + xcur, id2 = ynext * WIDTH + xnext;
Lock *first  = (id1 < id2) ? &pixelLocks[xcur][ycur] : &pixelLocks[xnext][ynext];
Lock *second = (id1 < id2) ? &pixelLocks[xnext][ynext] : &pixelLocks[xcur][ycur];
LOCK(first); LOCK(second);
// ... 更新 pixels[xcur][ycur] ...
UNLOCK(second); UNLOCK(first);
```
  - **D（单 `atomic { ... }` 事务块）**：为了**最大化并发度**，事务块应只包裹对两个共享像素的读-改-写最小临界区（绝不可包住整个 `while` 循环或 `nextPixel` 计算）：

```cpp
atomic {
    if (fabs(pixels[xcur][ycur] - pixels[xnext][ynext]) < 0.5)
        pixels[xcur][ycur] -= 0.1f;
    else
        pixels[xcur][ycur] += 0.1f;
}
```
- **Practice Problem 9（Harry Kane 点球模拟五问）**：
  - **A**：若无 `barrier()`，线程 0 可能在其他线程尚未跑完 100 万次模拟之前就提前打印 `lowest_so_far`，输出不完整的错误结果。
  - **B（每次模拟 > 1 秒）**：**能获得近乎完美的线性加速！** 计算耗时（>1 s）比一次 `atomicCAS`（几十 ns）大 7–8 个数量级，锁/缓存一致性开销占比趋近于 0。（仍可进一步优化为每线程先记录局部变量 `local_min`，循环全部结束后再统一更新全局 `lowest_so_far`。）
  - **C（每次模拟仅几条指令）**：**不能！加速比极差（甚至慢于单线程）！** 所有核心每隔几纳秒就疯狂调用 `atomicCAS(&lowest_so_far, ...)`，产生灾难性总线写失效争用。
    - **优化**：每个线程用局部私有变量 `local_min` 跑完整个 `for` 循环，最后只做 **1 次** 全局 `atomicCAS` 规约（彻底消除循环内全部通信）：

```cpp
int local_min = INT_MAX;
for (int i = 0; i < 1000000; i++) {
    simulate_random_kick(&ball_height);
    if (ball_height < local_min) local_min = ball_height;
}
// 退出循环后仅全局同步一次（且先做只读判断！）
while (local_min < lowest_so_far) {
    int old = lowest_so_far;
    if (local_min >= old) break;
    if (atomicCAS(&lowest_so_far, old, local_min) == old) break;
}
```
  - **D（保存 `lowest_vid` 的正确性 Bug）**：更新 `lowest_so_far` 与写入 `lowest_vid` **不是原子的**！例如：T1 发现新低 50 cm 并 CAS 更新 `lowest_so_far = 50`，在执行 `lowest_vid = vid1` 前被抢占；T2 发现更低 30 cm，CAS 更新 `lowest_so_far = 30` 并完成 `lowest_vid = vid2`；随后 T1 恢复执行 `lowest_vid = vid1`，把更优的 `vid2` 覆盖掉（或者两线程同时写 `Video` 结构体导致视频数据撕裂损坏）！
  - **E（普通锁最小化临界区方案）**：模拟放在锁外；先在锁外快速无锁只读过滤 `if (ball_height < lowest_so_far)`（或更优：线程内维护局部最优，只在循环末尾加锁一次；若限定仅重写 `for` 循环体，则使用 **Double-Checked Locking** 模式最小化进临界区频率与时长）：

```cpp
simulate_random_kick(&ball_height, &vid);
if (ball_height < lowest_so_far) {      // 无锁快速过滤，绝大多数迭代不进临界区
    lock(&my_lock);
    if (ball_height < lowest_so_far) {  // 进锁后二次确认！
        lowest_so_far = ball_height;
        lowest_vid = vid;
    }
    unlock(&my_lock);
}
```
- **Practice Problem 10（Graph A 与 Graph B 并行 `update(0)` 与 `update(1)` 死锁分析）**：
  - **Graph A**：`update(0)` 加锁顺序为 **`0 -> 3 -> 4 -> 2 -> 1`**；`update(1)` 加锁顺序为 **`1 -> 0 -> 2 -> 3 -> 4`**。**会发生死锁！** 例如：T0 先锁住 `0`，T1 先锁住 `1`；随后 T1 试图锁 `0` 阻塞，而 T0 顺次锁住 `3, 4, 2` 后试图锁 `1` 阻塞，形成 `0 <-> 1` 循环等待！
  - **Graph B**：`update(0)` 加锁顺序为 **`0 -> 1 -> 4`**；`update(1)` 加锁顺序为 **`1 -> 0 -> 2`**。**同样会发生死锁！** T0 锁住 `0` 等 `1`，T1 锁住 `1` 等 `0`，直接循环等待！（两张图只要把每个节点要锁的集合 `{id} U neighbor_ids` 按**节点编号升序排列**再依次加锁即可彻底消除死锁。）
- **Practice Problem 11（三锁死锁与高并发双字符串哈希表插入）**：
  - **A**：T0 锁序 `l1 → l2 → l3`，T1 锁序 `l3 → l2 → l1`，极易发生循环等待死锁（如 T0 持 `l1`、T1 持 `l3`，双方卡在 `l2` 或互等 `l1/l3`）。修复：强制所有线程按统一顺序 `l1 → l2 → l3` 加锁。
  - **B（高并发 `tableInsert`——细粒度每桶锁 + 升序加锁 + 处理 `idx1 == idx2`！）**：

```cpp
struct HashTable {
    Node* bins[NUM_BINS];
    Lock  binLocks[NUM_BINS]; // 每桶独立一把锁，最大化跨桶并发度
};

bool tableInsert(HashTable* table, string s1, string s2) {
    int idx1 = hashFunction(s1);
    int idx2 = hashFunction(s2);
    bool result = false;

    if (idx1 == idx2) {
        // 关键边界：两字符串哈希到同一桶，绝不能对同一把锁连续 lock 两次（否则自死锁！）
        lock(&table->binLocks[idx1]);
        if (!findInList(table->bins[idx1], s1) && !findInList(table->bins[idx1], s2)) {
            insertInList(table->bins[idx1], s1);
            if (s1 != s2) insertInList(table->bins[idx1], s2);
            result = true;
        }
        unlock(&table->binLocks[idx1]);
    } else {
        // 按桶下标升序加锁，彻底消除跨线程死锁！
        int lo = min(idx1, idx2), hi = max(idx1, idx2);
        lock(&table->binLocks[lo]);
        lock(&table->binLocks[hi]);
        if (!findInList(table->bins[idx1], s1) && !findInList(table->bins[idx2], s2)) {
            insertInList(table->bins[idx1], s1);
            insertInList(table->bins[idx2], s2);
            result = true;
        }
        unlock(&table->binLocks[hi]);
        unlock(&table->binLocks[lo]);
    }
    return result;
}
```
{% enddetails %}

{% details WA4 Practice Problem 12（A–E）完整推导：基于边锁的并发 BST 竞态漏洞与交替持锁修复 %}
原始 BST `t`：`E1 -> 35`，`35.L = E2 -> 10 (E4, E5)`，`35.R = E3 -> 100`，`100.L = E6 -> 50 (E8, E9)`，`100.R = E7 -> 150 (E10, E11)`。

- **A（`t.insert(40)` 的加锁/解锁序列）**：
  - 路径 `35 (40>35, R=E3) -> 100 (40<100, L=E6) -> 50 (40<50, L=E8) -> NULL`，因为原版 `insert_sync` 在锁下一条边前就释放当前边：
  $$\mathbf{L1,\; U1,\; L3,\; U3,\; L6,\; U6,\; L8,\; U8}$$
- **B（`t.remove_max()` 的加锁/解锁序列）**：
  - `remove_max_sync` 沿最右路径一路持锁到底（不提前释放），到达 `E11 -> NULL` 后解锁 `E11` 返回 `false`；回溯到节点 `150`（对应边 `E7`）时加锁 `E10`、执行 `E7->set(NULL)`、解锁 `E10`、删除 `150`，随后逐层向上解锁 `E7, E3, E1`：
  $$\mathbf{L1,\; L3,\; L7,\; L11,\; U11,\; L10,\; U10,\; U7,\; U3,\; U1}$$
- **C（`T1: t.insert(140)` 与 `T2: t.remove_max(&v)`，T1 先得 `E1`，最终树仅剩 4 个节点）**：
  - **(a) 具体并发交错序列**（漏洞根源：T1 在锁 `E10` 之前提前释放了 `E7`！）：
    1. T1 执行 `L1, U1, L3, U3, L7`，读取 `n = 150`，随后执行 **`U7`**（释放 `E7`！此时 T1 仍握着指向节点 `150` 的指针 `n`，正准备调用 `E10->lock()`）；
    2. T2 趁机抢入，完整执行 `L1, L3, L7, L11, U11, L10`，执行 **`E7->set(NULL)`**（将节点 `150` 从树中摘除！），执行 `U10`（注：即便在 `delete 150` 之前或之后，T1 拿到 `L10` 并向已摘除节点 `150` 的左子边 `E10` 写入 `new Node(140)`，再 `U10`；若 `delete 150` 已执行还会触发 Use-After-Free 内存破坏！），T2 完成 `delete 150, U7, U3, U1`；
    3. 节点 `140` 被挂到了已经脱离树（甚至已被释放）的节点 `150` 下面，**在整棵树中永久丢失**！
  - **(b) 最终树结构（仅剩 4 个节点：`35, 10, 100, 50`）**：

```text
         | E1
        (35)
     E2 /   \ E3
    (10)    (100)
   E4/\E5  E6/  \E7 (NULL)
          (50)
         E8/\E9
```
- **D（`T1: t.remove_max(&v)` 与 `T2: t.insert(200)`，T1 先得 `E1`，求 `v` 的所有可能值）**：
  - **唯一可能值：`v = 150`！**
  - 证明：`T1` 先获取了根边锁 **`E1`（`L1`）**，并且根据 `remove_max_sync` 的实现，`T1` 在整个递归摘除最大节点完成并回溯到根之前**绝不会释放 `E1`**！`T2` 在 `insert(200)` 第一步就调用 `root.lock()`（申请 `L1`），被迫一直阻塞在树根之外，直到 `T1` 彻底完成 `remove_max`（删掉 `150` 并赋值给 `v`）释放 `E1` 后，`T2` 才能进入树中插入 `200`。因此 `v` 只能是 `150`。
- **E（修改 `BST::insert_sync` 消除竞态并保持细粒度并发）**：
  - 改为标准的**边级交替持锁（Hand-over-Hand Locking）**：直到成功锁住子边 `next->lock()` **之后**，才调用 `e->unlock()` 释放父边（若发现重复值则释放 `e` 后返回 `false`）！

```cpp
bool BST::insert_sync(Edge *e, int val) {
    Node *n = e->get();
    if (n == NULL) {
        e->set(new Node(val));
        e->unlock();
        return true;
    }
    if (n->value == val) {
        e->unlock();           // 重复值退出前释放当前边锁
        return false;
    }
    Edge *next = (val < n->value) ? &n->left : &n->right;
    next->lock();              // 先锁子边（顺着树自顶向下单调锁序，无死锁！）
    e->unlock();               // 再解锁父边，确保 n 在访问 next 期间绝不会被 remove_max 摘除！
    return insert_sync(next, val);
}
```
{% enddetails %}
