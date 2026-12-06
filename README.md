# Stanford CS149：Parallel Computing（Fall 2025/2026 中文双版本）

是基于斯坦福大学 [CS149: Parallel Computing](https://gfxcourses.stanford.edu/cs149/fall25)（主讲：Kayvon Fatahalian & Kunle Olukotun）构建的中文双版本学习站。全站严格逐讲展开全部 **18 节官方课程讲义（L01–L18）**、**4 套独立书面作业（Written 1–4）** 与 **5 套官方 GitHub 编程实验（含最新 AWS Trainium2 NKI 与 2026 GPU Kernels）**，双版本共 56 页。

## 在线阅读

- 交互精学版：https://seanium.github.io/stanford-cs149-cn/guide/
- 讲义精译版：https://seanium.github.io/stanford-cs149-cn/

## 课程模块（28 节 / 双版本共 56 页）

- **模块 I（L01–L08）**：并行效率、多核 CPU 微架构、ISPC 抽象、并行分解思维、负载均衡与工作窃取、局部性与伪共享、GPU/CUDA 架构、数据并行与 Blelloch Scan
- **模块 II（L09–L13）**：DNN 高效推理、硬件专用化与 AI 芯片、Tile/NKI/Triton 编程、AI 数据中心映射、自动性能优化与编译
- **模块 III（L14–L18）**：缓存一致性（MSI/MESI/Directory）、同步与内存一致性模型（SC/TSO/Relaxed）、细粒度锁与无锁结构、事务内存 I/II 与全课总结
- **模块 IV（Written 1–4 + Asst 1–5）**：4 套独立书面作业全题详解，以及 `asst1`（SIMD/ISPC）、`asst2`（多线程 DAG 任务库）、`asst3`（CUDA 渲染器与 Scan）、`asst4-trainium2`（AWS Trainium2 NKI）、`asst5-kernels`（2026 GPU Kernel 优化）完整源码剖析

## 本地构建

```bash
npm install
npm run build
```
