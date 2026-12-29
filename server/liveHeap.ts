/**
 * liveHeap.ts — WHERE the memory still in use was allocated, by code position.
 *
 * WHY (2026-12-27). The gauges (heapDiag.ts) name about 200 MB of a heap that
 * measured 0.9 GB on a Sunday and 1.6 to 2.0 GB on a weekday. The rest had no
 * reader, and memory is three quarters of the hosting bill. V8's sampling heap
 * profiler answers it without a heap snapshot (which would stop the trading
 * loop for seconds): it notes the call stack of about one allocation per
 * HEAP_SAMPLE_BYTES and forgets the note when that memory is freed, so what is left
 * is an estimate of the live heap by the function that allocated it.
 *
 * COST. Sampling itself: no slowdown outside run-to-run noise (3 million
 * short-lived objects and 500,000 kept). A READING is not free: V8 first runs a
 * full, uninterrupted garbage collection, and the inspector has no way to skip
 * it. Measured 2026-12-28: 0.15 s with 160 MB live, 0.6 s with 800 MB, 1.0 to
 * 1.3 s with 1.6 GB, and the whole server waits. So a request never causes one:
 * a timer takes ONE reading a day in the hour from READ_HOUR_ET, when the
 * market is closed and the site is quietest.
 *
 * READING IT. The server bundle is minified, so a row is a position in
 * dist/index.cjs. `npx tsx scripts/live_heap_names.ts health.json` builds the
 * same commit with a source map and prints file, line and function.
 * It counts the JavaScript heap only, not Buffers (external memory).
 *
 * Part of the heap diagnostic: VOLTRADE_HEAP_DIAG=0 turns it off.
 */
import inspector from "node:inspector";
import { heapDiagEnabled } from "./heapDiag";

export const HEAP_SAMPLE_BYTES = 1024 * 1024;
/** the hour in New York in which the day's one reading is taken */
export const READ_HOUR_ET = 3;
export const CHECK_EVERY_MS = 10 * 60_000;
/** a server that just started has little to show yet */
export const MIN_UPTIME_MS = 30 * 60_000;
export const ROWS = 40;

export interface ProfileNode {
  callFrame: { functionName: string; url: string; lineNumber: number; columnNumber: number };
  selfSize: number;
  children: ProfileNode[];
}
export interface LiveHeapRow { at: string; mb: number }
export interface LiveHeap { read_at: string | null; total_mb: number; sample_kb: number; read_ms: number; rows: LiveHeapRow[] }

/** Live bytes per place in OUR code: an allocation inside Node or V8 itself
 *  (JSON.parse, zlib, Map growth) counts for the nearest caller of ours. */
export function summarize(head: ProfileNode, isOurs: (url: string) => boolean, rows = ROWS): { total: number; rows: LiveHeapRow[] } {
  const by = new Map<string, number>();
  let total = 0;
  const stack: { n: ProfileNode; at: string }[] = [{ n: head, at: "(node itself)" }];
  while (stack.length) {
    const { n, at } = stack.pop()!;
    const f = n.callFrame;
    const here = isOurs(f.url) ? `${f.url.slice(f.url.lastIndexOf("/") + 1)}:${f.lineNumber + 1}:${f.columnNumber + 1}` : at;
    if (n.selfSize) { by.set(here, (by.get(here) ?? 0) + n.selfSize); total += n.selfSize; }
    for (const c of n.children) stack.push({ n: c, at: here });
  }
  const mb = (b: number) => Math.round(b / 1024 / 102.4) / 10;
  return { total: mb(total), rows: Array.from(by, ([at, b]) => ({ at, mb: mb(b) })).sort((a, b) => b.mb - a.mb).slice(0, rows) };
}

let session: inspector.Session | null = null;
let last: LiveHeap | null = null;
let lastDay = "";
let startedAt = 0;
let timer: NodeJS.Timeout | null = null;

/** Call once, as early in the boot as possible: only allocations after it are seen. */
export function startLiveHeap(env: NodeJS.ProcessEnv = process.env): boolean {
  if (session || !heapDiagEnabled(env)) return false;
  try {
    const s = new inspector.Session();
    s.connect();
    s.post("HeapProfiler.startSampling", { samplingInterval: HEAP_SAMPLE_BYTES }, (err) => {
      if (err) console.error("[live-heap] sampling did not start:", err.message);
    });
    session = s;
    startedAt = Date.now();
    timer = setInterval(() => checkLiveHeap(), CHECK_EVERY_MS);
    timer.unref();
    return true;
  } catch (err) {
    console.error("[live-heap] not available:", err);
    return false;
  }
}

/** The last reading, never a new one: reading stops the server (see COST). */
export function liveHeap(): LiveHeap | null {
  return last;
}

const ET = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", hourCycle: "h23" });

/** The New York day a reading is due for, or null: once a day, in the quiet hour, half an hour after a start. */
export function readingDueFor(now: number, started: number, doneDay: string): string | null {
  const p = Object.fromEntries(ET.formatToParts(now).map((x) => [x.type, x.value]));
  const day = `${p.year}-${p.month}-${p.day}`;
  return Number(p.hour) === READ_HOUR_ET && now - started >= MIN_UPTIME_MS && day !== doneDay ? day : null;
}

/** The timer's step; returns whether it took a reading. */
export function checkLiveHeap(now = Date.now(), started = startedAt): boolean {
  const day = session ? readingDueFor(now, started, lastDay) : null;
  if (!day) return false;
  lastDay = day;
  readNow(now);
  return true;
}

function readNow(now: number): void {
  const t0 = performance.now();
  session?.post("HeapProfiler.getSamplingProfile", (err, res) => {
    if (err) { console.error("[live-heap] reading failed:", err.message); return; }
    const s = summarize(res.profile.head as ProfileNode, (u) => u !== "" && !u.startsWith("node:") && !u.includes("/node_modules/"));
    last = { read_at: new Date(now).toISOString(), total_mb: s.total, sample_kb: HEAP_SAMPLE_BYTES / 1024, read_ms: Math.round(performance.now() - t0), rows: s.rows };
  });
}

export function _stopLiveHeapForTests(): void {
  session?.disconnect();
  if (timer) clearInterval(timer);
  session = null; last = null; lastDay = ""; startedAt = 0; timer = null;
}
