window.trial = async (RAW, kind, o, settle = 4500, ms = 4500) => {
  const F = window.__F ??= window.fetch.bind(window), W = window.__W ??= window.Worker, GE = window.__GE ??= WebGL2RenderingContext.prototype.getExtension;
  const SS = window.__SS ??= WebGL2RenderingContext.prototype.texSubImage2D, GM = window.__GM ??= WebGL2RenderingContext.prototype.generateMipmap;
  window.fetch = (u, q) => { const s = String(u), i = s.indexOf('/space/moon/'); return F(i >= 0 && !s.includes('raw.githubusercontent') ? RAW + s.slice(i + 1).split('?')[0] : u, q); };
  WebGL2RenderingContext.prototype.getExtension = function (n) { return o.noKHR && n === 'KHR_parallel_shader_compile' ? null : GE.call(this, n); };
  const P = WebGL2RenderingContext.prototype, G = window.__G ??= { sh: P.shaderSource, dr: P.drawElements, ss: P.texSubImage2D };
  const moon = c => !(c.canvas instanceof HTMLCanvasElement && c.canvas.isConnected);
  P.shaderSource = function (sh, src) { let t = src; if (o.flat && src.includes('uMatch')) t = src.replace(/void main\(\)\{[\s\S]*$/, 'void main(){frag=vec4(texture(uWac,guv(uPatch.x+vD.x,uPatch.y+vD.y)).rrr,1.);}'); if (o.noShadow && src.includes('i<9')) t = src.replace('flat0<.42', 'flat0<-9.'); if (o.noVtf && src.includes('aPos.z*uPatch.w')) t = src.replace(/textureLod\(uHeightG,g,uHLodG\).r/, '0.').replace(/if\(uFine>0.\) hgt=[^;]*;/, ''); return G.sh.call(this, sh, t); };
  P.drawElements = function (...a) { if (o.noDraw) return; return G.dr.apply(this, a); };
  P.texSubImage2D = function (...a) { if (o.noSub && a[8]?.byteLength > 4e5) return; return G.ss.apply(this, a); };
  const wsrc = window.__wsrc ??= await (await F(RAW + 'new/moonReliefWorker.js')).text();
  window.Worker = function (u, q) {
    if (!String(u).includes('moonReliefWorker')) return new W(u, q);
    if (o.noWorker) throw new Error('no worker');
    return new W(URL.createObjectURL(new Blob(['self.__f=self.fetch.bind(self);self.fetch=(u,o)=>{const s=String(u),i=s.indexOf("/space/moon/");' + (o.noFine ? 'if(s.includes("/relief/"))return Promise.reject(new Error("off"));' : '') + 'return self.__f(i>=0?"' + RAW + '"+s.slice(i+1).split("?")[0]:u,o)};\n' + wsrc], { type: 'text/javascript' })));
  };
  const V = (window.__V ??= {}); if (!V[kind]) { (0, eval)((await (await F(RAW + kind + '/vtsf.js')).text()) + ';window.VTSF=VTSF'); V[kind] = window.VTSF; }
  document.body.innerHTML = '<div id=c style="position:fixed;inset:0;background:#000"></div>'; document.body.style.margin = 0;
  const fr = V[kind].mountSpaceFrame(document.getElementById('c'), { timeMs: Date.UTC(2026, 11, 27, 20, 0), scale: { c: 0, s: 1 }, getMapSeam: () => ({ zoom: .6, minZoom: 0, centerLatDeg: 35, centerLonDeg: -80 }), applyEarthAnchor() {}, recenterMap() {}, onExitToMap() {}, getTimeRate: () => 1 });
  window.__fr = fr; await new Promise(r => setTimeout(r, settle));
  const r = await window.moonFly(o.site ?? 'apollo15', ms, kind);
  const out = [kind + JSON.stringify(o), r.p95, 'n50 ' + r.over50, 'lost ' + r.lost, r.worst.split(' | ').slice(0, 5).join(' | '), 'LT ' + r.lt, fr.getState().focusId, /relief":true/.test(r.moon)].join(' / ');
  fr.dispose(); await new Promise(r => setTimeout(r, 700)); return out;
};
