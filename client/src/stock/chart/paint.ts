// paint: draws one frame of the stock chart on a canvas. A pure function of its input: no state, no clock.
import { decimalsFor, niceStep, pxPerBar, visibleIndexRange, xOf, type Viewport } from "../../bot/chart/scales";
import { withAlpha, type Theme } from "../../bot/chart/draw";
import { firstValue, group, ticks, type Macd, type PlacedMark, type Series } from "./series";

export type Style = "area" | "line" | "candles" | "bars";
export interface Overlay { key: string; label: string; color: string; values: ReadonlyArray<number | null> }
export interface Frame {
  s: Series; vp: Viewport; w: number; h: number; theme: Theme; style: Style;
  volume: boolean; lines: readonly Overlay[]; compare: readonly Overlay[];
  rsi: ReadonlyArray<number | null> | null; macd: Macd | null;
  marks: readonly PlacedMark[]; ref: number | null; cross: number | null; phone: boolean;
}
export const GUTTER = 58, AXIS = 24, PANE = 86, RAIL = 20;

export interface Layout { plotW: number; priceH: number; railY: number; rsiY: number; macdY: number; axisY: number }
export function layout(f: Pick<Frame, "w" | "h" | "rsi" | "macd" | "marks">): Layout {
  const axisY = f.h - AXIS, macdY = f.macd ? axisY - PANE : axisY, rsiY = f.rsi ? macdY - PANE : macdY, rail = f.marks.some((m) => m.kind !== "insider") ? RAIL : 0;
  return { plotW: Math.max(1, f.w - GUTTER), priceH: Math.max(40, rsiY - rail - 6), railY: rsiY - rail, rsiY, macdY, axisY };
}
/** x of a bar's middle */
export const midX = (i: number, vp: Viewport, plotW: number) => xOf(i + 0.5, vp, plotW);

export function paint(ctx: CanvasRenderingContext2D, f: Frame): void {
  const { s, vp, w, h, theme: t } = f, L = layout(f), n = s.bars.length;
  ctx.clearRect(0, 0, w, h);
  if (!n) return;
  const { first, last } = visibleIndexRange(vp, n), px = pxPerBar(vp, L.plotW), X = (i: number) => midX(i, vp, L.plotW);
  const comparing = f.compare.length > 0, font = (size: number, weight = 400) => `${weight} ${size}px ${t.font}`;
  const closes = s.bars.map((b) => b.close), base = closes[first] || 1;
  const T = (v: number, b = base) => (comparing ? (v / b - 1) * 100 : v);
  const thin = f.style === "candles" || f.style === "bars", groups = thin ? group(s.bars, first, last, Math.max(1, Math.ceil((f.style === "bars" ? 5 : 4) / px))) : [];

  // what is in view sets the scale: prices, and every line drawn over them
  let lo = Infinity, hi = -Infinity;
  const see = (v: number | null) => { if (v !== null && Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } };
  if (thin) for (const g of groups) { see(T(g.low)); see(T(g.high)); } else for (let i = first; i <= last; i++) see(T(closes[i]));
  const bases = f.compare.map((c) => firstValue(c.values, first));
  f.compare.forEach((c, j) => { if (bases[j] !== null) for (let i = first; i <= last; i++) see(c.values[i] === null ? null : T(c.values[i]!, bases[j]!)); });
  for (const o of f.lines) for (let i = first; i <= last; i++) see(o.values[i] === null ? null : T(o.values[i]!));
  if (f.ref !== null && !comparing) see(f.ref);
  if (!(hi > lo)) { const d = Math.abs(hi) * 0.01 || 1; lo -= d; hi += d; }
  const pad = (hi - lo) * 0.07; lo -= pad; hi += pad;
  const volH = f.volume ? L.priceH * 0.2 : 0, top = 8, bottom = L.priceH - (f.volume ? volH * 0.55 : 0);
  const Y = (v: number) => top + (1 - (v - lo) / (hi - lo)) * (bottom - top);

  // the newest value of each line, as pills in the margin, kept clear of each other from the top down
  const end = Math.min(last, n - 1), signed = (v: number, d: number) => { const x = Math.abs(v).toFixed(d); return `${Number(x) === 0 ? "" : v > 0 ? "+" : "\u2212"}${x}%`; };
  const newest = comparing ? [{ v: T(closes[end]), color: t.accent }, ...f.compare.flatMap((c, j) => { const q = c.values[end]; return q === null || bases[j] === null ? [] : [{ v: T(q, bases[j]!), color: c.color }]; })].sort((a, b) => b.v - a.v) : [{ v: closes[end], color: t.accent }];
  let under = -Infinity;
  const pills = newest.map((p) => { const y = Math.max(Math.min(L.priceH - 9, Math.max(10, Y(p.v))), under + 22), d = p.v < 1000 ? 2 : 0; under = y; return { y, color: p.color, text: comparing ? signed(p.v, Math.abs(p.v) >= 100 ? 0 : 1) : p.v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) }; });

  // grid and price labels
  ctx.lineWidth = 1; ctx.textBaseline = "middle"; ctx.font = font(12.5);
  const step = niceStep(hi - lo, Math.max(2, Math.floor((bottom - top) / 58))), dec = comparing ? decimalsFor(step) : Math.max(decimalsFor(step), step < 1 ? 2 : 0);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    const y = Math.round(Y(v)) + 0.5;
    ctx.strokeStyle = comparing && Math.abs(v) < step * 1e-6 ? t.gridStrong : t.grid; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(L.plotW, y); ctx.stroke();
    if (pills.some((p) => Math.abs(p.y - y) < 17)) continue; // a pill is there
    ctx.fillStyle = t.textFaint; ctx.textAlign = "right"; const r = Math.abs(v) < step * 1e-6 ? 0 : v;
    ctx.fillText(comparing ? signed(r, dec) : r.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }), w, y);
  }
  ctx.textAlign = "center";
  for (const k of ticks(s, vp, L.plotW, f.phone ? 46 : 66)) {
    const x = xOf(k.i, vp, L.plotW);
    if (x < 14 || x > L.plotW - 12) continue;
    ctx.strokeStyle = t.grid; ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, 0); ctx.lineTo(Math.round(x) + 0.5, L.axisY); ctx.stroke();
    ctx.fillStyle = t.textFaint; ctx.fillText(k.label, x, L.axisY + AXIS / 2 + 1);
  }

  ctx.save(); ctx.beginPath(); ctx.rect(0, 0, L.plotW, L.axisY); ctx.clip();
  if (f.volume) {
    const gs = thin ? groups : group(s.bars, first, last, Math.max(1, Math.ceil(3 / px)));
    const most = Math.max(1, ...gs.map((g) => g.volume));
    for (const g of gs) {
      const bw = Math.max(1, g.k * px * 0.72), bh = (g.volume / most) * volH;
      ctx.fillStyle = withAlpha(g.close >= g.open ? t.up : t.down, 0.32); ctx.fillRect(xOf(g.i, vp, L.plotW) - bw / 2, L.priceH - bh, bw, bh);
    }
  }
  const stroke = (vals: (i: number) => number | null, color: string, width: number, y: (v: number) => number, dash: number[] = []) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.setLineDash(dash); ctx.beginPath();
    let pen = false;
    for (let i = Math.max(0, first - 1); i <= Math.min(n - 1, last + 1); i++) { const v = vals(i); if (v === null) { pen = false; continue; } if (pen) ctx.lineTo(X(i), y(v)); else ctx.moveTo(X(i), y(v)); pen = true; }
    ctx.stroke(); ctx.setLineDash([]);
  };
  if (!thin) {
    if (f.style === "area" && !comparing) {
      const a = Math.max(0, first - 1), b = Math.min(n - 1, last + 1), g = ctx.createLinearGradient(0, top, 0, L.priceH);
      g.addColorStop(0, withAlpha(t.accent, 0.2)); g.addColorStop(1, withAlpha(t.accent, 0.02));
      ctx.fillStyle = g; ctx.beginPath(); ctx.moveTo(X(a), L.priceH);
      for (let i = a; i <= b; i++) ctx.lineTo(X(i), Y(T(closes[i])));
      ctx.lineTo(X(b), L.priceH); ctx.closePath(); ctx.fill();
    }
    stroke((i) => T(closes[i]), t.accent, 1.9, Y);
  } else {
    for (const g of groups) {
      const x = xOf(g.i, vp, L.plotW), up = g.close >= g.open, c = up ? t.up : t.down, bw = Math.max(1, Math.min(18, g.k * px * 0.66));
      ctx.strokeStyle = c; ctx.fillStyle = c; ctx.lineWidth = f.style === "bars" ? 1.6 : 1;
      const yo = Y(T(g.open)), yc = Y(T(g.close));
      ctx.beginPath(); ctx.moveTo(x, Y(T(g.high))); ctx.lineTo(x, Y(T(g.low)));
      if (f.style === "bars") { ctx.moveTo(x - bw / 2, yo); ctx.lineTo(x, yo); ctx.moveTo(x, yc); ctx.lineTo(x + bw / 2, yc); }
      ctx.stroke();
      if (f.style === "candles") ctx.fillRect(x - bw / 2, Math.min(yo, yc), bw, Math.max(1, Math.abs(yc - yo)));
    }
  }
  if (f.ref !== null && !comparing) { const y = Math.round(Y(f.ref)) + 0.5; ctx.strokeStyle = t.textFaint; ctx.lineWidth = 1; ctx.setLineDash([2, 4]); ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(L.plotW, y); ctx.stroke(); ctx.setLineDash([]); }
  for (const o of f.lines) stroke((i) => (o.values[i] === null ? null : T(o.values[i]!)), o.color, 1.4, Y);
  f.compare.forEach((c, j) => { if (bases[j] !== null) stroke((i) => (c.values[i] === null ? null : T(c.values[i]!, bases[j]!)), c.color, 1.7, Y); });

  // marks: insiders sit on the line, the rest on a rail under the prices
  const rail = L.railY + RAIL / 2;
  for (const m of f.marks) if (m.kind === "plant" && m.iEnd >= first && m.i <= last) {
    ctx.strokeStyle = t.red; ctx.lineWidth = 4; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(X(m.i), rail); ctx.lineTo(Math.max(X(m.iEnd), X(m.i) + 0.1), rail); ctx.stroke(); ctx.lineCap = "butt";
  }
  const used: number[] = [];
  for (const m of f.marks) if (m.i >= first && m.i <= last && m.kind !== "plant") {
    const x = X(m.i);
    if (m.kind === "insider") {
      ctx.fillStyle = m.buy ? t.up : t.text; ctx.strokeStyle = t.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, Y(T(closes[m.i])), 5, 0, 7); ctx.fill(); ctx.stroke(); continue;
    }
    if (used.some((u) => Math.abs(u - x) < 13)) continue; // letters would lie on each other; zoom in to see both
    used.push(x);
    ctx.fillStyle = m.kind === "report" ? t.accent : t.textDim; ctx.beginPath(); ctx.arc(x, rail, 7.5, 0, 7); ctx.fill();
    ctx.fillStyle = t.surface; ctx.font = font(10.5, 700); ctx.textAlign = "center"; ctx.fillText(m.kind === "report" ? "R" : "D", x, rail + 0.8);
  }

  // the two lower panes
  const paneHead = (y: number, name: string) => { ctx.fillStyle = t.textFaint; ctx.font = font(12); ctx.textAlign = "left"; ctx.fillText(name, 2, y + 11); ctx.strokeStyle = t.gridStrong; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, y + 0.5); ctx.lineTo(L.plotW, y + 0.5); ctx.stroke(); };
  if (f.rsi) {
    const y = (v: number) => L.rsiY + 8 + (1 - v / 100) * (PANE - 14);
    paneHead(L.rsiY, "RSI"); ctx.fillStyle = withAlpha(t.purple, 0.07); ctx.fillRect(0, y(70), L.plotW, y(30) - y(70));
    stroke((i) => f.rsi![i], t.purple, 1.5, y);
  }
  if (f.macd) {
    paneHead(L.macdY, "MACD");
    let m = 0; for (let i = first; i <= last; i++) for (const v of [f.macd.line[i], f.macd.signal[i], f.macd.hist[i]]) if (v !== null) m = Math.max(m, Math.abs(v));
    const y = (v: number) => L.macdY + PANE / 2 + 1 - (v / (m || 1)) * (PANE / 2 - 9);
    const bw = Math.max(1, px * 0.6);
    for (let i = first; i <= last; i++) { const v = f.macd.hist[i]; if (v !== null) { ctx.fillStyle = withAlpha(t.textDim, 0.3); ctx.fillRect(X(i) - bw / 2, Math.min(y(0), y(v)), bw, Math.max(0.8, Math.abs(y(v) - y(0)))); } }
    stroke((i) => f.macd!.line[i], t.accent, 1.5, y); stroke((i) => f.macd!.signal[i], t.orange, 1.3, y);
  }
  if (f.cross !== null && f.cross >= 0 && f.cross < n) {
    const x = X(f.cross), y = Y(T(closes[f.cross]));
    ctx.strokeStyle = t.textFaint; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, 0); ctx.lineTo(Math.round(x) + 0.5, L.axisY); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = t.accent; ctx.strokeStyle = t.surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 7); ctx.fill(); ctx.stroke();
  }
  ctx.restore();

  // pane labels in the gutter, and the last price as a pill
  ctx.font = font(12); ctx.textAlign = "right"; ctx.fillStyle = t.textFaint;
  if (f.rsi) for (const v of [70, 30]) ctx.fillText(String(v), w, L.rsiY + 8 + (1 - v / 100) * (PANE - 14));
  if (f.macd) ctx.fillText("0", w, L.macdY + PANE / 2 + 1);
  for (const p of pills) { ctx.font = font(12, 600); const tw = Math.min(GUTTER - 4, ctx.measureText(p.text).width + 10); ctx.fillStyle = p.color; ctx.beginPath(); ctx.roundRect(w - tw, p.y - 10, tw, 20, 5); ctx.fill(); ctx.fillStyle = t.surface; ctx.textAlign = "center"; ctx.fillText(p.text, w - tw / 2, p.y + 0.5); }
}
