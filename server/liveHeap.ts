/**
 * liveHeap.ts — WHERE the memory still in use was allocated, by code position.
 *
 * WHY (2026-12-27). The gauges (heapDiag.ts) name about 200 MB of a heap that
 * measured 0.9 GB on a Sunday and 1.6 to 2.0 GB on a weekday. The rest had no
 * reader, and memory is three quarters of the hosting bill. V8's sampling heap
 * profiler answers it without a heap snapshot (which would stop the trading
 * loop for seconds): it notes the call stack of about one allocation per
 * SAMPLE_BYTES and forgets the note when that memory is freed, so what is left
 * is an estimate of the live heap by the function that allocated it.
 *
 * COST, measured on Node 22 (3 million short-lived objects and 500,000 kept):
 * no slowdown outside run-to-run noise; one reading took about 60 ms with 157 MB
 * live. A reading is therefore taken at most once per READ_EVERY_MS and never
 * at a health request's expense: the request gets the last one.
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

export const SAMPLE_BYTES = 1024 * 1024;
export const READ_EVERY_MS = 15 * 60_000;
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
let lastAt = 0;

/** Call once, as early in the boot as possible: only allocations after it are seen. */
export function startLiveHeap(env: NodeJS.ProcessEnv = process.env): boolean {
  if (session || !heapDiagEnabled(env)) return false;
  try {
    const s = new inspector.Session();
    s.connect();
    s.post("HeapProfiler.startSampling", { samplingInterval: SAMPLE_BYTES }, (err) => {
      if (err) console.error("[live-heap] sampling did not start:", err.message);
    });
    session = s;
    return true;
  } catch (err) {
    console.error("[live-heap] not available:", err);
    return false;
  }
}

/** The last reading; a new one is taken after this call when it is due. */
export function liveHeap(now = Date.now()): LiveHeap | null {
  if (session && now - lastAt >= READ_EVERY_MS) {
    lastAt = now;
    setImmediate(readNow, now);
  }
  return last;
}

function readNow(now: number): void {
  const t0 = performance.now();
  session?.post("HeapProfiler.getSamplingProfile", (err, res) => {
    if (err) { console.error("[live-heap] reading failed:", err.message); return; }
    const s = summarize(res.profile.head as ProfileNode, (u) => u !== "" && !u.startsWith("node:") && !u.includes("/node_modules/"));
    last = { read_at: new Date(now).toISOString(), total_mb: s.total, sample_kb: SAMPLE_BYTES / 1024, read_ms: Math.round(performance.now() - t0), rows: s.rows };
  });
}

export function _stopLiveHeapForTests(): void {
  session?.disconnect();
  session = null; last = null; lastAt = 0;
}
