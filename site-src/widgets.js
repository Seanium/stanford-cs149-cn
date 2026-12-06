// Bespoke Interactive Labs for Stanford CS149: Parallel Computing
(function () {
  const REGISTRY = {
    'cs149-amdahl-simd'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · 多核 × SIMD 联合加速与 Amdahl 串行瓶颈</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>可并行比例 p (%)</span><span class="w-val" data-vp>95%</span></span><input type="range" min="50" max="100" step="1" value="95" data-p /></label>
          <label class="w-field"><span class="w-field-row"><span>CPU 核心数 C</span><span class="w-val" data-vc>8 cores</span></span><input type="range" min="1" max="64" step="1" value="8" data-c /></label>
          <label class="w-field"><span class="w-field-row"><span>SIMD 向量宽 W (lanes)</span><span class="w-val" data-vw>8 (AVX2)</span></span><input type="range" min="1" max="16" step="1" value="8" data-w /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const pEl = el.querySelector('[data-p]'), cEl = el.querySelector('[data-c]'), wEl = el.querySelector('[data-w]');
      const vp = el.querySelector('[data-vp]'), vc = el.querySelector('[data-vc]'), vw = el.querySelector('[data-vw]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const p = +pEl.value / 100, C = +cEl.value, W = +wEl.value;
        vp.textContent = `${(p*100).toFixed(0)}%`; vc.textContent = `${C} cores`; vw.textContent = `${W} lanes`;
        const maxPar = C * W;
        const speedup = 1 / ((1 - p) + p / maxPar);
        const eff = (speedup / maxPar) * 100;
        const limit = p < 1 ? (1 / (1 - p)).toFixed(1) + '×' : '∞';
        badge.textContent = `实测上限 ${speedup.toFixed(1)}× · 硬件并行度 ${maxPar}×`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">理论总并行度 C×W</div><div class="w-kpi-val">${maxPar}×</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Amdahl 实际加速比</div><div class="w-kpi-val" style="color:var(--primary)">${speedup.toFixed(2)}×</div></div>
          <div class="w-kpi"><div class="w-kpi-label">绝对渐近上限 1/(1-p)</div><div class="w-kpi-val">${limit}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">硬件并行效率</div><div class="w-kpi-val">${eff.toFixed(1)}%</div></div>
        `;
      }
      [pEl, cEl, wEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cs149-mesi-sim'(el) {
      const EVENTS = [
        { k: 'r0', n: 'Core 0 Read (Cold)', s0: 'E (Exclusive)', s1: 'I (Invalid)', bus: 'BusRd → 内存响应，独占无共享', note: '独享缓存行：后续 Core 0 写入可直接静默升级 E→M，零总线流量！' },
        { k: 'r1', n: 'Core 1 Read (Shared)', s0: 'S (Shared)', s1: 'S (Shared)', bus: 'BusRd → Core 0 降级 E→S', note: '两核同时持有只读副本（S），读操作均在 L1 本地命中' },
        { k: 'w1', n: 'Core 1 Write (Upgrade)', s0: 'I (Invalid)', s1: 'M (Modified)', bus: 'BusUpgr / BusRdX → 失效 Core 0', note: '写失效协议（Write-Invalidate）：必须先将 Core 0 副本置为 I 才能写入' },
        { k: 'w0', n: 'Core 0 Write (False Sharing)', s0: 'M (Modified)', s1: 'I (Invalid)', bus: 'BusRdX → Core 1 Flush 回写 + 失效', note: '若两核高频交替写同一 64B Cache Line 的不同字段，将触发 Ping-Pong 总线风暴（False Sharing）' }
      ];
      let cur = 'r0';
      function render() {
        const e = EVENTS.find(x => x.k === cur) || EVENTS[0];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互状态机 · MESI 监听缓存一致性协议与 False Sharing 追踪</div>
            <span class="w-badge">64B Cache Line</span>
          </div>
          <div class="w-btn-group" style="margin:0.5rem 0;">${EVENTS.map(x => `<button type="button" class="w-btn ${x.k===cur?'active':''}" data-k="${x.k}">${x.n}</button>`).join('')}</div>
          <div class="w-kpis">
            <div class="w-kpi"><div class="w-kpi-label">Core 0 L1 状态</div><div class="w-kpi-val" style="color:var(--primary)">${e.s0}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">Core 1 L1 状态</div><div class="w-kpi-val" style="color:var(--primary)">${e.s1}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">总线事务</div><div class="w-kpi-val" style="font-size:0.78rem;">${e.bus}</div></div>
          </div>
          <div style="font-size:0.84rem;color:var(--text-muted);margin-top:0.5rem;">${e.note}</div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
