// skyBuildWorker.ts: reads and thins traces beside the archive stream (skyBuild.ts).
// One worker thread by night on the server, one per core at a desk.
import { parentPort } from "node:worker_threads";
import { dayFlights, type HexFlights } from "./pastFlights.ts";
import { DAY_SLOTS, countSlots, heldTrace, holdTrace, mergeTraces, type HeldTrace } from "./skyFill.ts";
import { ByteWriter, SKY_COARSE, SKY_COARSE_DEG, SKY_FINE, SKY_FINE_DEG, cutTrack, encodeAircraft, hexKey, markGaps, parseTraceFile, thinTrack, type SkyTolerance, type SourceTrace, type TraceAt } from "./skyDay.ts";

export interface TraceJob { off: number; size: number; bytes: Uint8Array | null; held?: HeldTrace }
export type Order = { op: "hold" | "build"; jobs: TraceJob[]; t0: number; win: Array<[number, number]> };
export interface Answer { index: TraceAt[]; pieces: Array<{ level: 0 | 1; key: number; bytes: Uint8Array }>; flights: HexFlights[]; held: HeldTrace[]; slots: number[]; fixes: number; kept: [number, number]; bad: number }

function build(tr: SourceTrace, t0: number, a: Answer): void {
  const day = tr.fixes.filter((f) => f.t >= t0 && f.t < t0 + 86_400);
  a.fixes += day.length;
  if (!day.length) return;
  countSlots(a.slots, day.map((f) => f.t), t0);
  const flown = dayFlights(day);
  if (flown.length) a.flights.push({ hex: tr.hex, flags: tr.flags, flights: flown });
  const callAt = (from: number, to: number): string => { // the callsign most positions of this stretch carried
    const n = new Map<string, number>();
    for (const f of day) if (f.t >= from && f.t <= to && f.c) n.set(f.c, (n.get(f.c) ?? 0) + 1);
    let best = "", most = 0;
    n.forEach((v, k) => { if (v > most) { most = v; best = k; } });
    return best;
  };
  const level = (lv: 0 | 1, tol: SkyTolerance, deg: number) => {
    const src = tol.ground ? day : day.filter((f) => f.alt !== "ground");
    const thin = thinTrack(markGaps(src.map((f) => ({ t: f.t, la: f.la, lo: f.lo, alt: f.alt }))), tol);
    a.kept[lv] += thin.length;
    cutTrack(thin, t0, deg).forEach((pts, key) => {
      const w = new ByteWriter(256);
      encodeAircraft(w, { hex: tr.hex, flags: tr.flags, rg: tr.rg, ty: tr.ty, c: callAt(pts[0].t, pts[pts.length - 1].t), pts }, t0 + (key >>> 16) * 3600);
      a.pieces.push({ level: lv, key, bytes: w.done() });
    });
  };
  level(0, SKY_FINE, SKY_FINE_DEG);
  level(1, SKY_COARSE, SKY_COARSE_DEG);
}

export function carryOut(o: Order): Answer {
  const a: Answer = { index: [], pieces: [], flights: [], held: [], slots: new Array<number>(DAY_SLOTS).fill(0), fixes: 0, kept: [0, 0], bad: 0 };
  for (const j of o.jobs) {
    try {
      const tr = j.bytes ? parseTraceFile(Buffer.from(j.bytes.buffer, j.bytes.byteOffset, j.bytes.byteLength)) : null;
      if (j.bytes && !tr) { a.bad++; continue; }
      if (tr) a.index.push({ key: hexKey(tr.hex), off: j.off, size: j.size });
      if (o.op === "hold") { const h = tr && holdTrace(tr, o.t0, o.win); if (h) a.held.push(h); continue; }
      const whole = j.held ? mergeTraces(tr, heldTrace(j.held, o.t0), o.t0, o.win) : tr;
      if (whole) build(whole, o.t0, a);
    } catch (e) {
      a.bad++;
      if (a.bad === 1) console.warn("[sky] unreadable trace:", (e as Error).message);
    }
  }
  return a;
}

if (parentPort) {
  const port = parentPort;
  port.on("message", (o: Order) => port.postMessage(carryOut(o)));
}
