// paint: draws one frame of the stock chart on a canvas. A pure function of its input: no state, no clock.
import { decimalsFor, niceStep, pxPerBar, visibleIndexRange, xOf, type Viewport } from "../../bot/chart/scales";
import { withAlpha, type Theme } from "../../bot/chart/draw";
import { firstValue, group, ticks, type Macd, type PlacedMark, type Series } from "./series";

export type Style = "area" | "line" | "candles" | "bars";
export interface Overlay { key: string; label: string; color: string; dash?: number[]; values: ReadonlyArray<number | null> }
export interface Frame {
  s: Series; vp: Viewport; w: number; h: number; theme: Theme; style: Style;
  volume: boolean; lines: readonly Overlay[]; compare: readonly Overlay[];
  rsi: ReadonlyArray<number | null> | null; macd: Macd | null;
  marks: readonly PlacedMark[]; ref: number | null; cross: number | null; phone: boolean; ink: Ink;
}
export const GUTTER = 58, AXIS = 28, PANE = 78, RAIL = 18;
/** The two colours of direction: a light mint and a deeper rose, apart in lightness as well as hue, so they hold for colour-blind readers. */
export interface Ink { up: string; down: string }

export interface Layout { plotW: number; priceH: number; railY: number; rsiY: number; macdY: number; axisY: number }
export function layout(f: Pick<Frame, "w" | "h" | "rsi" | "macd" | "marks">): Layout {
  const axisY = f.h - AXIS, macdY = f.macd ? axisY - PANE : axisY, rsiY = f.rsi ? macdY - PANE : macdY, rail = f.marks.some((m) => m.kind !== "insider") ? RAIL : 0;
  return { plotW: Math.max(1, f.w - GUTTER), priceH: Math.max(40, rsiY - rail - 6), railY: rsiY - rail, rsiY, macdY, axisY };
}
/** x of a bar's middle */
export const midX = (i: number, vp: Viewport, plotW: number) => xOf(i + 0.5, vp, plotW);

export function paint(ctx: CanvasRenderingContext2D, f: Frame): void {
  const { s, vp, w, h, theme: t, ink } = f, L = layout(f), n = s.bars.length;
  ctx.clearRect(0, 0, w, h);
  if (!n) return;
  const { first, last } = visibleIndexRange(vp, n), px = pxPerBar(vp, L.plotW), X = (i: number) => midX(i, vp, L.plotW);
  const comparing = f.compare.length > 0, font = (size: number, weight = 400) => `${weight} ${size}px ${t.font}`;
  const closes = s.bars.map((b) => b.close), base = closes[first] || 1, cross = f.cross !== null && f.cross >= 0 && f.cross < n ? f.cross : null;
  const T = (v: number, b = base) => (comparing ? (v / b - 1) * 100 : v);
  const thin = f.style === "candles" || f.style === "bars", groups = thin ? group(s.bars, first, last, Math.max(1, Math.ceil((f.style === "bars" ? 6 : 5) / px))) : [];

  // what is in view sets the scale: prices, and every line drawn over them
  let lo = Infinity, hi = -Infinity;
  const see = (v: number | null) => { if (v !== null && Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } };
  if (thin) for (const g of groups) { see(T(g.low)); see(T(g.high)); } else for (let i = first; i <= last; i++) see(T(closes[i]));
  const bases = f.compare.map((c) => firstValue(c.values, first));
  f.compare.forEach((c, j) => { if (bases[j] !== null) for (let i = first; i <= last; i++) see(c.values[i] === null ? null : T(c.values[i]!, bases[j]!)); });
  for (const o of f.lines) for (let i = first; i <= last; i++) see(o.values[i] === null ? null : T(o.values[i]!));
  if (f.ref !== null && !comparing) see(f.ref);
  if (!(hi > lo)) { const d = Math.abs(hi) * 0.01 || 1; lo -= d; hi += d; }
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  const volH = f.volume ? L.priceH * 0.13 : 0, top = 10, bottom = L.priceH - (f.volume ? volH + 14 : 0);
  const Y = (v: number) => top + (1 - (v - lo) / (hi - lo)) * (bottom - top);

  // the newest value of each line, written in the margin and kept clear of each other from the top down
  const end = Math.min(last, n - 1), signed = (v: number, d: number) => { const x = Math.abs(v).toFixed(d); return `${Number(x) === 0 ? "" : v > 0 ? "+" : "\u2212"}${x}%`; };
  const newest = comparing ? [{ v: T(closes[end]), color: t.accent }, ...f.compare.flatMap((c, j) => { const q = c.values[end]; return q === null || bases[j] === null ? [] : [{ v: T(q, bases[j]!), color: c.color }]; })].sort((a, b) => b.v - a.v) : [{ v: closes[end], color: "" }];
  let under = -Infinity;
  const tags = newest.map((p) => { const y = Math.max(Math.min(L.priceH - 9, Math.max(10, Y(p.v))), under + 18), d = p.v < 1000 ? 2 : 0; under = y; return { y, color: p.color, text: comparing ? signed(p.v, Math.abs(p.v) >= 100 ? 0 : 1) : p.v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) }; });

  // a few faint lines and their prices
  ctx.lineWidth = 1; ctx.textBaseline = "middle"; ctx.font = font(12);
  const step = niceStep(hi - lo, Math.max(2, Math.floor((bottom - top) / (f.phone || f.h < 400 ? 58 : 84)))), dec = comparing ? decimalsFor(step) : Math.max(decimalsFor(step), step < 1 ? 2 : 0);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    const y = Math.round(Y(v)) + 0.5, zero = comparing && Math.abs(v) < step * 1e-6;
    ctx.strokeStyle = zero ? t.gridStrong : t.grid; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(L.plotW, y); ctx.stroke();
    if (tags.some((p) => Math.abs(p.y - y) < 15)) continue; // a newer number is there
    ctx.fillStyle = t.textFaint; ctx.textAlign = "right"; const r = Math.abs(v) < step * 1e-6 ? 0 : v;
    ctx.fillText(comparing ? signed(r, dec) : r.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }), w, y);
  }
  ctx.textAlign = "center"; ctx.fillStyle = t.textFaint;
  for (const k of ticks(s, vp, L.plotW, f.phone ? 50 : 84)) {
    const x = xOf(k.i, vp, L.plotW);
    if (x > 16 && x < L.plotW - 12) ctx.fillText(k.label, x, L.axisY + AXIS / 2 + 3);
  }

  ctx.save(); ctx.beginPath(); ctx.rect(0, 0, L.plotW, L.axisY); ctx.clip();
  if (f.volume) {
    const k = Math.max(1, Math.ceil(4 / px)), gs = group(s.bars, first, last, k), most = Math.max(1, ...gs.map((g) => g.volume));
    for (const g of gs) {
      const bw = Math.max(1, g.k * px * 0.62), bh = (g.volume / most) * volH, at = cross !== null && Math.floor(cross / k) === Math.floor((g.i - 0.01) / k);
      ctx.fillStyle = withAlpha(t.textFaint, at ? 0.85 : 0.26); ctx.fillRect(xOf(g.i, vp, L.plotW) - bw / 2, L.priceH - bh, bw, bh);
    }
  }
  const stroke = (vals: (i: number) => number | null, color: string, width: number, y: (v: number) => number, dash: number[] = []) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.lineCap = dash.length ? "butt" : "round"; ctx.setLineDash(dash); ctx.beginPath();
    let pen = false;
    for (let i = Math.max(0, first - 1); i <= Math.min(n - 1, last + 1); i++) { const v = vals(i); if (v === null) { pen = false; continue; } if (pen) ctx.lineTo(X(i), y(v)); else ctx.moveTo(X(i), y(v)); pen = true; }
    ctx.stroke(); ctx.setLineDash([]); ctx.lineCap = "butt";
  };
  if (f.ref !== null && !comparing) { const y = Math.round(Y(f.ref)) + 0.5; ctx.strokeStyle = withAlpha(t.textFaint, 0.6); ctx.lineWidth = 1; ctx.setLineDash([1, 4]); ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(L.plotW, y); ctx.stroke(); ctx.setLineDash([]); }
  // averages lie under the price, so the price always reads first
  for (const o of f.lines) stroke((i) => (o.values[i] === null ? null : T(o.values[i]!)), o.color, 1.25, Y, o.dash);
  f.compare.forEach((c, j) => { if (bases[j] !== null) stroke((i) => (c.values[i] === null ? null : T(c.values[i]!, bases[j]!)), c.color, 1.5, Y); });
  if (!thin) {
    const main = (alpha: number) => {
      if (f.style === "area" && !comparing) {
        const a = Math.max(0, first - 1), b = Math.min(n - 1, last + 1), g = ctx.createLinearGradient(0, Math.min(...closes.slice(a, b + 1).map((c) => Y(c))), 0, bottom);
        g.addColorStop(0, withAlpha(t.accent, 0.17 * alpha)); g.addColorStop(1, withAlpha(t.accent, 0));
        ctx.fillStyle = g; ctx.beginPath(); ctx.moveTo(X(a), bottom);
        for (let i = a; i <= b; i++) ctx.lineTo(X(i), Y(T(closes[i])));
        ctx.lineTo(X(b), bottom); ctx.closePath(); ctx.fill();
      }
      stroke((i) => T(closes[i]), withAlpha(t.accent, alpha), 1.75, Y);
    };
    if (cross === null) main(1);
    else { // the line up to the day being read stays lit
      const x = X(cross);
      ctx.save(); ctx.beginPath(); ctx.rect(x, 0, L.plotW - x, L.axisY); ctx.clip(); main(0.32); ctx.restore();
      ctx.save(); ctx.beginPath(); ctx.rect(0, 0, x, L.axisY); ctx.clip(); main(1); ctx.restore();
    }
  } else {
    for (const g of groups) {
      const x = Math.round(xOf(g.i, vp, L.plotW)) + 0.5, c = g.close >= g.open ? ink.up : ink.down, bw = Math.max(1, Math.min(14, g.k * px * 0.6));
      const yo = Y(T(g.open)), yc = Y(T(g.close));
      ctx.strokeStyle = f.style === "candles" ? withAlpha(c, 0.75) : c; ctx.fillStyle = c; ctx.lineWidth = f.style === "bars" ? 1.4 : 1;
      ctx.beginPath(); ctx.moveTo(x, Y(T(g.high))); ctx.lineTo(x, Y(T(g.low)));
      if (f.style === "bars") { ctx.moveTo(x - bw / 2, yo); ctx.lineTo(x, yo); ctx.moveTo(x, yc); ctx.lineTo(x + bw / 2, yc); }
      ctx.stroke();
      if (f.style === "candles") { ctx.beginPath(); ctx.roundRect(x - bw / 2, Math.min(yo, yc), bw, Math.max(1, Math.abs(yc - yo)), Math.min(1.5, bw / 4)); ctx.fill(); }
    }
  }

  // marks keep quiet until the reader is on them: insiders on the line, the rest on a thin rail under the prices
  const rail = L.railY + RAIL / 2, on = (m: PlacedMark) => cross !== null && (m.kind === "plant" ? cross >= m.i && cross <= m.iEnd : Math.abs(m.i - cross) * px <= 7);
  for (const m of f.marks) if (m.kind === "plant" && m.iEnd >= first && m.i <= last) {
    ctx.strokeStyle = withAlpha(ink.down, on(m) ? 1 : 0.6); ctx.lineWidth = 2; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(X(m.i), rail); ctx.lineTo(Math.max(X(m.iEnd), X(m.i) + 1), rail); ctx.stroke(); ctx.lineCap = "butt";
  }
  const used: number[] = [];
  for (const m of f.marks) if (m.i >= first && m.i <= last && m.kind !== "plant") {
    const x = X(m.i);
    if (m.kind === "insider") {
      const y = Y(T(closes[m.i])), c = m.buy ? ink.up : t.textDim;
      ctx.fillStyle = m.buy || on(m) ? c : t.surface; ctx.strokeStyle = c; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, on(m) ? 5 : 3.75, 0, 7);
      ctx.save(); ctx.lineWidth = 5; ctx.strokeStyle = t.surface; ctx.stroke(); ctx.restore(); ctx.fill(); ctx.stroke(); continue;
    }
    if (used.some((u) => Math.abs(u - x) < 12)) continue; // letters would lie on each other; zoom in to see both
    used.push(x);
    ctx.font = font(11, 500); ctx.textAlign = "center"; const tw = 7;
    ctx.fillStyle = t.surface; ctx.fillRect(x - tw, rail - 7, tw * 2, 14);
    ctx.fillStyle = on(m) ? t.text : t.textFaint; ctx.fillText(m.kind === "report" ? "E" : "D", x, rail + 0.8);
  }

  // the two lower panes
  const pane = (y: number, name: string) => { ctx.fillStyle = t.textFaint; ctx.font = font(12); ctx.textAlign = "left"; ctx.fillText(name, 0, y + 9); };
  const guide = (y: number) => { ctx.strokeStyle = t.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, Math.round(y) + 0.5); ctx.lineTo(L.plotW, Math.round(y) + 0.5); ctx.stroke(); };
  const rsiY = (v: number) => L.rsiY + 14 + (1 - (v - 10) / 80) * (PANE - 20);
  if (f.rsi) { guide(rsiY(70)); guide(rsiY(30)); stroke((i) => f.rsi![i], t.textDim, 1.25, rsiY); pane(L.rsiY, "RSI"); }
  if (f.macd) {
    let m = 0; for (let i = first; i <= last; i++) for (const v of [f.macd.line[i], f.macd.signal[i], f.macd.hist[i]]) if (v !== null) m = Math.max(m, Math.abs(v));
    const y = (v: number) => L.macdY + PANE / 2 + 5 - (v / (m || 1)) * (PANE / 2 - 9), bw = Math.max(1, px * 0.5);
    guide(y(0));
    for (let i = first; i <= last; i++) { const v = f.macd.hist[i]; if (v !== null) { ctx.fillStyle = withAlpha(t.textFaint, 0.28); ctx.fillRect(X(i) - bw / 2, Math.min(y(0), y(v)), bw, Math.max(0.8, Math.abs(y(v) - y(0)))); } }
    stroke((i) => f.macd!.signal[i], t.textFaint, 1.1, y, [3, 3]); stroke((i) => f.macd!.line[i], t.textDim, 1.25, y); pane(L.macdY, "MACD");
  }
  const dot = (x: number, y: number, c: string) => { ctx.fillStyle = withAlpha(c, 0.2); ctx.beginPath(); ctx.arc(x, y, 8, 0, 7); ctx.fill(); ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x, y, 3.25, 0, 7); ctx.fill(); };
  ctx.restore();

  if (cross !== null) {
    const x = Math.round(X(cross)) + 0.5;
    ctx.strokeStyle = withAlpha(t.textFaint, 0.55); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, L.priceH); if (L.rsiY < L.axisY) { ctx.moveTo(x, L.rsiY); ctx.lineTo(x, L.axisY); } ctx.stroke();
    dot(x, Y(T(closes[cross])), t.accent);
    f.compare.forEach((c, j) => { const v = c.values[cross]; if (v !== null && bases[j] !== null) dot(x, Y(T(v, bases[j]!)), c.color); });
  } else if (!thin && last === n - 1) dot(X(n - 1), Y(T(closes[n - 1])), t.accent);

  ctx.font = font(12); ctx.textAlign = "right"; ctx.fillStyle = t.textFaint;
  if (f.rsi) for (const v of [70, 30]) ctx.fillText(String(v), w, rsiY(v));
  for (const p of tags) {
    ctx.font = font(12, 500); ctx.textAlign = "right"; ctx.fillStyle = t.text; ctx.fillText(p.text, w, p.y + 0.5);
    if (p.color) { const tw = ctx.measureText(p.text).width; ctx.fillStyle = p.color; ctx.beginPath(); ctx.arc(w - tw - 7, p.y, 2.75, 0, 7); ctx.fill(); }
  }
}
