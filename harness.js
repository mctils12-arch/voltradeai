// temporary: timing a Moon flight in a page
window.moonRun = async (RAW, kind, site, ms, settle = 2500) => {
  const F = window.fetch.bind(window);
  window.fetch = (u, o) => { const s = String(u), i = s.indexOf('/space/moon/'); return F(i >= 0 && !s.includes('raw.githubusercontent') ? RAW + s.slice(i + 1) : u, o); };
  const W = window.Worker, wsrc = await (await F(RAW + 'new/moonReliefWorker.js')).text();
  window.Worker = function (u, o) {
    if (!String(u).includes('moonReliefWorker')) return new W(u, o);
    window.__w = 'worker';
    return new W(URL.createObjectURL(new Blob(['self.__f=self.fetch.bind(self);self.fetch=(u,o)=>{const s=String(u),i=s.indexOf("/space/moon/");return self.__f(i>=0?"' + RAW + '"+s.slice(i+1):u,o)};\n' + wsrc], { type: 'text/javascript' })));
  };
  await new Promise(async (ok, no) => { const e = document.createElement('script'); e.src = URL.createObjectURL(new Blob([(await (await F(RAW + kind + '/vtsf.js')).text()) + ';window.VTSF=VTSF'], { type: 'text/javascript' })); e.onload = ok; e.onerror = no; document.head.append(e); });
  document.body.innerHTML = '<div id=c style="position:fixed;inset:0;background:#000"></div>'; document.body.style.margin = 0;
  const fr = VTSF.mountSpaceFrame(document.getElementById('c'), { timeMs: Date.UTC(2026, 11, 27, 20, 0), scale: { c: 0, s: 1 }, getMapSeam: () => ({ zoom: .6, minZoom: 0, centerLatDeg: 35, centerLonDeg: -80 }), applyEarthAnchor() {}, recenterMap() {}, onExitToMap() {}, getTimeRate: () => 1 });
  window.__fr = fr; await new Promise(r => setTimeout(r, settle));
  return window.moonFly(site, ms, kind);
};
window.moonFly = async (site, ms, kind) => {
  const fr = window.__fr, lt = []; const t0 = performance.now(); let last = t0, on = true; const g = [], at = [];
  const po = new PerformanceObserver(l => l.getEntries().forEach(e => lt.push([Math.round(e.startTime - t0), Math.round(e.duration)]))); po.observe({ entryTypes: ['longtask'] });
  const loop = () => { const n = performance.now(); g.push(n - last); at.push(n - t0); last = n; if (on) requestAnimationFrame(loop); }; requestAnimationFrame(loop);
  if (site) fr.flyToSite(site); else fr.flyTo('moon');
  await new Promise(r => setTimeout(r, ms)); on = false; po.disconnect();
  const s = [...g].sort((a, b) => a - b), q = p => +s[Math.floor(s.length * p)].toFixed(1), st = fr.getState();
  return { kind, site, n: g.length, p50: q(.5), p95: q(.95), p99: q(.99), worst: g.map((x, i) => [Math.round(at[i]), Math.round(x)]).sort((a, b) => b[1] - a[1]).slice(0, 8).join(' | '), over50: g.filter(x => x > 50).length, lost: Math.round(g.reduce((a, x) => a + Math.max(0, x - 17), 0)), lt: lt.join(' | '), moon: JSON.stringify(st.moonGlobe), w: window.__w, vis: document.visibilityState, size: innerWidth + 'x' + innerHeight + '@' + devicePixelRatio };
};
window.glSlow = [];
window.glWatch = () => {
  const t0 = performance.now();
  for (const P of [WebGL2RenderingContext.prototype, CanvasRenderingContext2D.prototype]) for (const k of Object.getOwnPropertyNames(P)) {
    const d = Object.getOwnPropertyDescriptor(P, k); if (typeof d.value !== 'function' || k === 'constructor') continue;
    const f = d.value;
    P[k] = function (...a) { const t = performance.now(), r = f.apply(this, a), dt = performance.now() - t; if (dt > 12) glSlow.push(`${Math.round(t - t0)} ${k} ${Math.round(dt)}` + (k.startsWith('tex') ? ' ' + a.filter(x => typeof x === 'number').slice(2, 8).join(',') : '')); return r; };
  }
};
window.sumWatch = () => {
  let sums = {}, start = performance.now(); window.__big = []; const t0 = start;
  const wrap = (o, k, name) => { const f = o[k]; if (typeof f !== 'function') return; o[k] = function (...a) { const t = performance.now(), r = f.apply(this, a), s = sums[name] ??= [0, 0]; s[0] += performance.now() - t; s[1]++; return r; }; };
  for (const [P, n] of [[WebGL2RenderingContext.prototype, 'gl.'], [CanvasRenderingContext2D.prototype, '2d.']]) for (const k of Object.getOwnPropertyNames(P)) { const d = Object.getOwnPropertyDescriptor(P, k); if (typeof d.value === 'function' && k !== 'constructor') wrap(P, k, n + k); }
  wrap(window, 'fetch', 'fetch'); wrap(window, 'createImageBitmap', 'cib');
  const raf = window.requestAnimationFrame.bind(window), st = window.setTimeout.bind(window);
  const cb = (f, n) => function (...a) { const t = performance.now(); const before = JSON.stringify(sums); sums = {}; f.apply(this, a); const dt = performance.now() - t; if (dt > 45) __big.push(`${Math.round(t - t0)} ${n} ${Math.round(dt)}: ` + Object.entries(sums).sort((x, y) => y[1][0] - x[1][0]).slice(0, 5).map(([k, v]) => `${k} ${Math.round(v[0])}/${v[1]}`).join(', ')); };
  window.requestAnimationFrame = f => raf(cb(f, 'raf')); window.setTimeout = (f, ms) => st(cb(f, 'timer'), ms);
};
window.loaf = () => { window.__loaf = []; new PerformanceObserver(l => l.getEntries().forEach(e => { if (e.duration > 60) __loaf.push(`${Math.round(e.startTime)} +${Math.round(e.duration)} rs${Math.round(e.renderStart ? e.renderStart - e.startTime : -1)}: ` + e.scripts.sort((a, b) => b.duration - a.duration).slice(0, 3).map(s => `${s.invoker}|${s.sourceFunctionName}@${s.sourceCharPosition} ${Math.round(s.duration)} pause${Math.round(s.pauseDuration)} fl${Math.round(s.forcedStyleAndLayoutDuration)}`).join(' ; ')); })).observe({ type: 'long-animation-frame', buffered: true }); };
window.spot = (id, lon, lat) => { const L = VTSF.LUNAR_SITES; if (!L.some(s => s.id === id)) L.push({ ...L[0], id, mission: id, lon, lat }); };
window.zoomIn = async (n, ms) => { const cv = document.querySelector('#c canvas'), x = innerWidth / 2, y = innerHeight / 2; for (let i = 0; i < n; i++) { cv.dispatchEvent(new WheelEvent('wheel', { deltaY: -240, clientX: x, clientY: y, bubbles: true, cancelable: true })); await new Promise(r => setTimeout(r, 150)); } await new Promise(r => setTimeout(r, ms)); const s = __fr.getState(); return [Math.round(s.distM - 1737400), JSON.stringify(s.moonGlobe)].join(' '); };
window.marks = () => { window.__ev = []; let last = performance.now(), row = []; window.__mk = l => { const n = performance.now(); if (l === 'start') { row = []; last = n; return; } row.push(l + ' ' + Math.round(n - last)); last = n; if (l === 'drawImage') { const tot = row.reduce((a, r) => a + +r.split(' ')[1], 0); if (tot > 40) __ev.push(Math.round(n) + ' frame ' + tot + ': ' + row.filter(r => +r.split(' ')[1] > 3).join(',')); } }; const raf = requestAnimationFrame.bind(window); window.requestAnimationFrame = f => raf(t => { const s = performance.now(); f(t); const d = performance.now() - s; if (d > 60) __ev.push(Math.round(s) + ' raf ' + Math.round(d)); }); new PerformanceObserver(l => l.getEntries().forEach(e => { if (e.duration > 60) __ev.push(Math.round(e.startTime) + ' LONG ' + Math.round(e.duration)); })).observe({ entryTypes: ['longtask'] }); };
