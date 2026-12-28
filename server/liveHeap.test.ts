import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { _stopLiveHeapForTests, checkLiveHeap, liveHeap, readingDueFor, startLiveHeap, summarize, type ProfileNode } from "./liveHeap";

afterEach(_stopLiveHeapForTests);
const node = (url: string, line: number, selfSize: number, children: ProfileNode[] = []): ProfileNode =>
  ({ callFrame: { functionName: "", url, lineNumber: line, columnNumber: 4 }, selfSize, children });
const MB = 1024 * 1024;

test("memory allocated inside Node counts for the caller of ours; the same place adds up; largest first", () => {
  const ours = (u: string) => u.startsWith("/app/dist");
  const head = node("", 0, 0, [
    node("/app/dist/index.cjs", 9, 1 * MB, [node("node:internal/zlib", 3, 5 * MB)]),
    node("/app/dist/index.cjs", 9, 2 * MB),
    node("/app/dist/index.cjs", 20, 3 * MB, [node("/app/dist/index.cjs", 30, 10 * MB)]),
    node("node:internal/x", 1, 0.5 * MB),
  ]);
  assert.deepEqual(summarize(head, ours), { total: 21.5, rows: [
    { at: "index.cjs:31:5", mb: 10 }, { at: "index.cjs:10:5", mb: 8 }, { at: "index.cjs:21:5", mb: 3 }, { at: "(node itself)", mb: 0.5 },
  ] });
  assert.equal(summarize(head, ours, 2).rows.length, 2);
});

test("the real profiler finds what is kept and forgets what was dropped; asking for it never takes a reading", async () => {
  assert.equal(startLiveHeap({}), true);
  assert.equal(startLiveHeap({}), false, "started once");
  const kept: object[] = [];
  for (let i = 0; i < 300_000; i++) { kept.push({ i, s: `row ${i} ${"x".repeat(60)}` }); JSON.stringify({ i, dropped: true }).split(","); }
  const quiet = Date.parse("2026-12-28T08:10:00Z"); // 03:10 in New York
  assert.equal(checkLiveHeap(Date.parse("2026-12-28T15:00:00Z"), 0), false, "10:00 in New York: the market is open");
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(liveHeap(), null, "a health request gets nothing rather than stopping the server for a reading");
  assert.equal(checkLiveHeap(quiet, 0), true);
  await new Promise((r) => setImmediate(() => setImmediate(r)));
  const h = liveHeap()!;
  assert.ok(h.rows.some((r) => r.at.startsWith("liveHeap.test.ts:") && r.mb > 10), JSON.stringify(h.rows.slice(0, 5)));
  assert.equal(checkLiveHeap(quiet + 10 * 60_000, 0), false, "one reading a day");
  assert.equal(liveHeap(), h);
  assert.equal(kept.length, 300_000);
});

test("off with the heap diagnostic's own switch", () => {
  assert.equal(startLiveHeap({ VOLTRADE_HEAP_DIAG: "0" }), false);
  assert.equal(liveHeap(), null);
});

test("a reading is due once a day from 03:00 to 04:00 in New York, summer and winter, never just after a start", () => {
  const at = (iso: string) => Date.parse(iso);
  assert.equal(readingDueFor(at("2026-12-28T08:00:00Z"), 0, ""), "2026-12-28");
  assert.equal(readingDueFor(at("2026-07-28T07:59:00Z"), 0, ""), "2026-07-28");
  for (const t of ["2026-12-28T07:59:00Z", "2026-12-28T09:00:00Z", "2026-12-28T14:30:00Z", "2026-12-28T20:59:00Z"]) assert.equal(readingDueFor(at(t), 0, ""), null, t);
  assert.equal(readingDueFor(at("2026-12-28T08:20:00Z"), 0, "2026-12-28"), null, "already done");
  assert.equal(readingDueFor(at("2026-12-28T08:20:00Z"), at("2026-12-28T08:00:00Z"), ""), null, "20 minutes after a start");
});
