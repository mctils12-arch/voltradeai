import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { READ_EVERY_MS, _stopLiveHeapForTests, liveHeap, startLiveHeap, summarize, type ProfileNode } from "./liveHeap";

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

test("the real profiler finds what is kept and forgets what was dropped; a request never waits for it", async () => {
  assert.equal(startLiveHeap({}), true);
  assert.equal(startLiveHeap({}), false, "started once");
  const kept: object[] = [];
  for (let i = 0; i < 300_000; i++) { kept.push({ i, s: `row ${i} ${"x".repeat(60)}` }); JSON.stringify({ i, dropped: true }).split(","); }
  const t = Date.now();
  assert.equal(liveHeap(t), null, "the first request gets nothing rather than waiting");
  await new Promise((r) => setImmediate(() => setImmediate(r)));
  const h = liveHeap(t + 1)!;
  assert.ok(h.rows.some((r) => r.at.startsWith("liveHeap.test.ts:") && r.mb > 10), JSON.stringify(h.rows.slice(0, 5)));
  assert.equal(liveHeap(t + READ_EVERY_MS - 1), h, "no new reading before it is due");
  assert.equal(kept.length, 300_000);
});

test("off with the heap diagnostic's own switch", () => {
  assert.equal(startLiveHeap({ VOLTRADE_HEAP_DIAG: "0" }), false);
  assert.equal(liveHeap(), null);
});
