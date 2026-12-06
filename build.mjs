import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',                slug: '',                    part: 'Overview', short: '课程总览与并行体系全景',   title: 'Stanford CS149：Parallel Computing（Fall 2025/2026 中文双版本）',      subtitle: 'Kayvon Fatahalian & Kunle Olukotun：全部 18 讲逐讲精研 + 书面题 + 5 套官方 Lab（含 Trainium2 与 2026 Kernels）', group: '课程总览' },
  { file: 'lec01-efficiency.md',     slug: 'lec01-efficiency',    part: 'Lec 01',   short: 'L01 并行效率与硬件动机',   title: 'Lecture 01：为什么需要并行？功耗墙、硬件效率与性能演进',                 subtitle: 'Dennard 缩放终结、多核/SIMD/专用硬件趋势与并行软件性能思维', group: '模块 I · 多核、SIMD 与 GPU（L01–L08）' },
  { file: 'lec02-multicore1.md',     slug: 'lec02-multicore1',    part: 'Lec 02',   short: 'L02 现代多核 CPU 微架构',  title: 'Lecture 02：现代多核处理器——超标量、SIMD 与硬件多线程',                 subtitle: 'ILP、向量指令（AVX/SSE）、延迟隐藏（SMT）与片上存储带宽约束', group: '模块 I · 多核、SIMD 与 GPU（L01–L08）' },
  { file: 'lec03-multicore2.md',     slug: 'lec03-multicore2',    part: 'Lec 03',   short: 'L03 并行编程抽象与 ISPC',  title: 'Lecture 03：并行编程抽象与 ISPC（SPMD on SIMD）模型',                   subtitle: '共享地址空间、消息传递、数据并行抽象与 ISPC 跨通道 Gang 执行机制', group: '模块 I · 多核、SIMD 与 GPU（L01–L08）' },
  { file: 'lec04-thoughtprocess.md', slug: 'lec04-thoughtprocess',part: 'Lec 04',   short: 'L04 并行化思维与任务分解', title: 'Lecture 04：并行编程思维——分解、分配、编排与映射四步法',               subtitle: '任务依赖图、静态 vs 动态分配、通信最小化与局部性设计范式', group: '模块 I · 多核、SIMD 与 GPU（L01–L08）' },
  { file: 'lec05-perfopt1.md',       slug: 'lec05-perfopt1',      part: 'Lec 05',   short: 'L05 性能优化 I：负载调度', title: 'Lecture 05：并行性能优化 I——负载均衡、动态调度与工作窃取',               subtitle: '分块粒度权衡、中心任务队列争用与分布式 Work-Stealing 双端队列', group: '模块 I · 多核、SIMD 与 GPU（L01–L08）' },
  { file: 'lec06-perfopt2.md',       slug: 'lec06-perfopt2',      part: 'Lec 06',   short: 'L06 性能优化 II：局部性',  title: 'Lecture 06：并行性能优化 II——访存局部性、通信界与伪共享',               subtitle: '时间/空间局部性、Cache Blocking、通信-计算比与 False Sharing 消除', group: '模块 I · 多核、SIMD 与 GPU（L01–L08）' },
  { file: 'lec07-gpuarch.md',        slug: 'lec07-gpuarch',       part: 'Lec 07',   short: 'L07 GPU 架构与 CUDA',     title: 'Lecture 07：GPU 硬件架构与 CUDA 编程模型深度剖析',                      subtitle: 'SM 调度、Warp SIMT 执行、寄存器/Shared Memory 占用率与 CUDA 内存层级', group: '模块 I · 多核、SIMD 与 GPU（L01–L08）' },
  { file: 'lec08-dataparallel.md',   slug: 'lec08-dataparallel',  part: 'Lec 08',   short: 'L08 数据并行与 Scan 原语', title: 'Lecture 08：数据并行思维——Prefix Sum（Scan）与 Stream Compaction',     subtitle: 'Blelloch 上扫/下扫 O(N) 工作高效 Scan、Filter/Compact 与并行图/渲染应用', group: '模块 I · 多核、SIMD 与 GPU（L01–L08）' },
  { file: 'lec09-dnninference.md',   slug: 'lec09-dnninference',  part: 'Lec 09',   short: 'L09 深度神经网络高效推理', title: 'Lecture 09：深度神经网络推理系统与算子计算特征分析',                    subtitle: 'CNN/Transformer 算术强度、Prefill/Decode 瓶颈、量化与 KV Cache', group: '模块 II · AI 加速器与集群优化（L09–L13）' },
  { file: 'lec10-accelerators.md',   slug: 'lec10-accelerators',  part: 'Lec 10',   short: 'L10 硬件专用化与 AI 芯片', title: 'Lecture 10：硬件专用化——Tensor Core、TPU 脉动阵列与 Trainium',          subtitle: '为何通用核心触顶、矩阵引擎数据流、片上 SRAM（SBUF）与能效数量级跃升', group: '模块 II · AI 加速器与集群优化（L09–L13）' },
  { file: 'lec11-proghardware.md',   slug: 'lec11-proghardware',  part: 'Lec 11',   short: 'L11 专用 AI 硬件编程模型', title: 'Lecture 11：专用 AI 加速器编程——Tile 抽象、NKI、Triton 与显式 DMA',     subtitle: '从 SIMT 线程级转向 Tile/张量级编程、片上内存显式管理与双缓冲流水线', group: '模块 II · AI 加速器与集群优化（L09–L13）' },
  { file: 'lec12-aidatacenter.md',   slug: 'lec12-aidatacenter',  part: 'Lec 12',   short: 'L12 大规模 AI 数据中心映射',title: 'Lecture 12：将大规模 AI 工作负载映射到数据中心集群',                    subtitle: 'DP/TP/PP/EP 映射、NVLink/Scale-Out 带宽层级与集合通信延迟隐藏', group: '模块 II · AI 加速器与集群优化（L09–L13）' },
  { file: 'lec13-aiperfopt.md',      slug: 'lec13-aiperfopt',     part: 'Lec 13',   short: 'L13 AI 自动性能与编译优化',title: 'Lecture 13：自动化 AI 性能优化、调度空间搜索与编译器栈',                subtitle: 'Halide/TVM/Triton 调度解耦、算子融合、Auto-tuning 与代码生成', group: '模块 II · AI 加速器与集群优化（L09–L13）' },
  { file: 'lec14-coherence.md',      slug: 'lec14-coherence',     part: 'Lec 14',   short: 'L14 缓存一致性协议',       title: 'Lecture 14：多核缓存一致性——Snooping（MSI/MESI）与 Directory 协议',    subtitle: '写失效 vs 写更新、状态机转换、总线带宽墙与大规模目录协议扩展', group: '模块 III · 缓存一致性与并发同步（L14–L18）' },
  { file: 'lec15-consistency.md',    slug: 'lec15-consistency',   part: 'Lec 15',   short: 'L15 同步与内存一致性模型', title: 'Lecture 15：线程同步原语与硬件内存一致性模型（SC / TSO / Relaxed）',     subtitle: 'Store Buffer 重排、顺序一致性、x86 TSO、ARM 弱序与 Memory Fence', group: '模块 III · 缓存一致性与并发同步（L14–L18）' },
  { file: 'lec16-finegrained.md',    slug: 'lec16-finegrained',   part: 'Lec 16',   short: 'L16 细粒度同步与无锁结构', title: 'Lecture 16：细粒度锁、乐观并发与无锁（Lock-Free）数据结构',              subtitle: 'Hand-over-Hand 锁、原子 CAS、ABA 问题与无锁链表/队列正确性证明', group: '模块 III · 缓存一致性与并发同步（L14–L18）' },
  { file: 'lec17-transactions.md',   slug: 'lec17-transactions',  part: 'Lec 17',   short: 'L17 事务内存（TM）I',      title: 'Lecture 17：事务内存（Transactional Memory）I——原子语义与实现',        subtitle: '乐观并发、Read/Write Set 追踪、冲突检测、版本管理与 STM/HTM 权衡', group: '模块 III · 缓存一致性与并发同步（L14–L18）' },
  { file: 'lec18-wrapup.md',         slug: 'lec18-wrapup',        part: 'Lec 18',   short: 'L18 事务内存 II 与总复盘', title: 'Lecture 18：事务内存 II（硬件 HTM 边界）与 CS149 全课总结',             subtitle: 'Intel TSX/HTM 缓存容量中止、组合性优势与全栈并行计算原则闭环', group: '模块 III · 缓存一致性与并发同步（L14–L18）' },
  { file: 'written1.md',             slug: 'written1',            part: 'WA 1',     short: 'WA1 多核架构与 ISPC/SIMD',title: 'Stanford CS149 书面作业 1（WA1）：多核微架构、流水线、缓存与 ISPC / SIMD',subtitle: '峰值算力公式、DAG 关键路径与 ILP、多线程延迟隐藏与 SIMD 分化全题详解', group: '模块 IV · 官方书面题与 5 大 Lab 源码' },
  { file: 'written2.md',             slug: 'written2',            part: 'WA 2',     short: 'WA2 算子融合、CUDA 与同步',title: 'Stanford CS149 书面作业 2（WA2）：算子融合、SIMD/CUDA 分化、同步与 Roofline',subtitle: 'Roofline 拐点、ISPC/CUDA Warp 分化代价、CSR 数据并行扫描与 Amdahl 定律', group: '模块 IV · 官方书面题与 5 大 Lab 源码' },
  { file: 'written3.md',             slug: 'written3',            part: 'WA 3',     short: 'WA3 专用硬件与 Line Buffer',title: 'Stanford CS149 书面作业 3（WA3）：专用硬件局部性、Line Buffer 与 Meta-Pipelining',subtitle: 'Line Buffer 双缓冲行数证明、2D 分块 Halo 权衡、AI 加速器调度与异构性能建模', group: '模块 IV · 官方书面题与 5 大 Lab 源码' },
  { file: 'written4.md',             slug: 'written4',            part: 'WA 4',     short: 'WA4 缓存一致性与并发结构',title: 'Stanford CS149 书面作业 4（WA4）：缓存一致性（MSI）、LL/SC、内存模型与无锁并发',subtitle: 'MSI 总线事务与伪共享、LL/SC 仲裁与 ABA、TSO/弱内存序重排及细粒度锁证明', group: '模块 IV · 官方书面题与 5 大 Lab 源码' },
  { file: 'lab-asst1.md',            slug: 'lab-asst1',           part: 'Asst 1',   short: 'Asst 1 CPU SIMD & ISPC',  title: 'Asst 1 源码精解：多核 CPU 线程、手写 SIMD 向量化与 ISPC 实战',          subtitle: 'Mandelbrot 负载均衡、手写 Vector Intrinsics、ISPC Gang/Task 与 K-Means', group: '模块 IV · 官方书面题与 5 大 Lab 源码' },
  { file: 'lab-asst2.md',            slug: 'lab-asst2',           part: 'Asst 2',   short: 'Asst 2 任务图运行时库',    title: 'Asst 2 源码精解：手写高性能多线程线程池与异步 DAG 任务依赖执行库',       subtitle: 'Spinning vs Sleeping 线程池、条件变量同步与 `runAsyncWithDeps` 拓扑调度', group: '模块 IV · 官方书面题与 5 大 Lab 源码' },
  { file: 'lab-asst3.md',            slug: 'lab-asst3',           part: 'Asst 3',   short: 'Asst 3 CUDA 渲染器与 Scan',title: 'Asst 3 源码精解：CUDA Exclusive Scan、Find Repeats 与高性能并行圆渲染器', subtitle: 'Blelloch Scan、像素 Tile 分块裁剪、Shared Memory 过滤与保序 Alpha 混合', group: '模块 IV · 官方书面题与 5 大 Lab 源码' },
  { file: 'lab-asst4-trainium2.md',  slug: 'lab-asst4-trainium2', part: 'Asst 4',   short: 'Asst 4 AWS Trainium2 NKI', title: 'Asst 4 源码精解：AWS Trainium2 专用 AI 加速器与 NKI Kernel 编程',      subtitle: 'NeuronCore SBUF/PSUM 片上存储架构、显式 DMA 搬运、矩阵引擎与 FlashAttention', group: '模块 IV · 官方书面题与 5 大 Lab 源码' },
  { file: 'lab-asst5-kernels.md',    slug: 'lab-asst5-kernels',   part: 'Asst 5',   short: 'Asst 5 2026 GPU Kernels',  title: 'Asst 5 源码精解：2026 前沿 GPU / AI Kernel 极限优化实战',               subtitle: '官方 `asst5-kernels`（2026.03 最新版）完整源码拆解、瓶颈分析与优化路径', group: '模块 IV · 官方书面题与 5 大 Lab 源码' }
];

const UPSTREAM_URL = 'https://gfxcourses.stanford.edu/cs149/fall25';
const REPO_URL = 'https://github.com/Seanium/stanford-cs149-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[((?:[^\[\]]|\[[^\]]*\])*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b([^>]*?)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2] + m[3], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '讲义精译版'} · Stanford CS149</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">Stanford CS149<span>${isGuide ? '交互精学版' : '讲义精译版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">讲义精译版</a>
      </nav>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">课程官网 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '讲义精译版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原课：<a href="${UPSTREAM_URL}" target="_blank" rel="noopener">Stanford CS149 (Fall 2025/2026) ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至讲义精译版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一节 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一节 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function pruneStaleDirs(dir, validNames, preserve = new Set()) {
  if (!fs.existsSync(dir)) return;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (!ent.isDirectory() || preserve.has(ent.name)) continue;
    if (!validNames.has(ent.name)) fs.rmSync(path.join(dir, ent.name), { recursive: true, force: true });
  }
}

function build() {
  const validSlugs = new Set(CHAPTERS.filter(c => c.slug).map(c => c.slug));
  pruneStaleDirs(OUT_DIR, validSlugs, new Set(['assets', 'guide']));
  pruneStaleDirs(path.join(OUT_DIR, 'guide'), validSlugs, new Set(['assets']));
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
    }
  }
  console.log(`Built Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
