// vessel_history probe (2026-12-08, Part 3 item 6 / sc-3): reads the permanent per-day vessel summaries for a
// few MMSIs over a bounded window; local copy first, then R2; every day reported local / r2 / absent / error.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import zlib from "zlib";
import { Readable } from "stream";
import { fileURLToPath } from "node:url";
import type { R2Client } from "./r2Client";
import {
  dayRange, parseIds, scanGz, vesselHistoryProbe, VH_MAX_DAYS, VH_MAX_IDS, VH_PREFIX,
} from "./vesselHistory";
import { DIAG_PROBES, sanitizeDiag } from "./diag";

const here = path.dirname(fileURLToPath(import.meta.url));
const ASEAN = "563435000";
const OTHER = "232007052";
const row = (i: string, d: string, n: number) => JSON.stringify({ i, d, n, t0: 1, t1: 2, bbox: [1, 103, 1.3, 104], pl: [[1.2, 103.9], [1.25, 104.0]] });
const gz = (lines: string[]) => zlib.gzipSync(Buffer.from(lines.join("\n") + "\n"));

function fakeClient(objects: Record<string, Buffer>, calls: string[]): R2Client {
  return {
    configured: true,
    async getObject(key: string) { calls.push(key); return objects[key] ? { ok: true, body: objects[key] } : { ok: false, status: 404 }; },
  } as unknown as R2Client;
}

test("ids and windows are bounded and validated", () => {
  assert.deepEqual(parseIds(`${ASEAN}, ${ASEAN},${OTHER}`), [ASEAN, OTHER]);
  assert.equal(parseIds(""), null);
  assert.equal(parseIds("12345"), null, "an MMSI is nine digits");
  assert.equal(parseIds(Array.from({ length: VH_MAX_IDS + 1 }, (_, k) => String(100000000 + k)).join(",")), null);
  assert.deepEqual(dayRange("2026-07-31", "2026-08-02"), ["2026-07-31", "2026-08-01", "2026-08-02"]);
  assert.equal(dayRange("2026-08-02", "2026-07-31"), null);
  assert.equal(dayRange("2026-07-01", "2026-09-30"), null, `at most ${VH_MAX_DAYS} days`);
  assert.equal(dayRange("2026-07-01", "../../x"), null);
});

test("scanGz parses only the wanted ids and skips malformed lines", async () => {
  const seen: unknown[] = [];
  const bad = await scanGz(Readable.from(gz([row(ASEAN, "2026-09-15", 7), row(OTHER, "2026-09-15", 3), `{"i":"${ASEAN}",broken`])), new Set([ASEAN]), (r) => seen.push(r));
  assert.equal(seen.length, 1);
  assert.equal((seen[0] as { n: number }).n, 7);
  assert.equal(bad, 1, "the malformed wanted line is counted");
});

test("local copy first, R2 next, absent days listed, never a silent zero", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vh-"));
  fs.mkdirSync(path.join(base, "vessels_tracks"));
  fs.writeFileSync(path.join(base, "vessels_tracks", "2026-09-16.jsonl.gz"), gz([row(ASEAN, "2026-09-16", 40)]));
  const calls: string[] = [];
  const client = fakeClient({ [`${VH_PREFIX}2026-09-15.jsonl.gz`]: gz([row(ASEAN, "2026-09-15", 12), row(OTHER, "2026-09-15", 9)]) }, calls);
  const r = await vesselHistoryProbe({ mmsi: `${ASEAN},${OTHER}`, from: "2026-09-14", to: "2026-09-16" }, { baseDir: base, client }) as any;
  assert.deepEqual(r.days, { requested: 3, local: 1, r2: 1, absent: ["2026-09-14"], error: [] });
  assert.deepEqual(calls, [`${VH_PREFIX}2026-09-14.jsonl.gz`, `${VH_PREFIX}2026-09-15.jsonl.gz`], "a day held locally is never fetched");
  assert.equal(r.vessels[ASEAN].rows, 2);
  assert.equal(r.vessels[ASEAN].first_day, "2026-09-15");
  assert.equal(r.vessels[ASEAN].last_day, "2026-09-16");
  assert.equal(r.vessels[ASEAN].fixes, 52);
  assert.equal(r.vessels[OTHER].rows, 1);
  assert.equal(r.vessels[ASEAN].days[0].pl, undefined, "polylines only on request");
  const withPts = await vesselHistoryProbe({ mmsi: ASEAN, from: "2026-09-16", to: "2026-09-16", points: "1" }, { baseDir: base, client }) as any;
  assert.deepEqual(withPts.vessels[ASEAN].days[0].pl, [[1.2, 103.9], [1.25, 104.0]]);
});

test("errors are reported, not thrown; no server source -> a stated error", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vh-"));
  const client = { configured: true, async getObject() { throw new Error("boom"); } } as unknown as R2Client;
  const r = await vesselHistoryProbe({ mmsi: ASEAN, from: "2026-09-14", to: "2026-09-14" }, { baseDir: base, client }) as any;
  assert.deepEqual(r.days.error, ["2026-09-14"]);
  assert.match(String((await vesselHistoryProbe({ mmsi: ASEAN, from: "2026-09-14", to: "2026-09-14" }, null)).error), /not registered/);
  assert.match(String((await vesselHistoryProbe({ mmsi: "x", from: "2026-09-14", to: "2026-09-14" }, { baseDir: base, client: null })).error), /nine-digit/);
});

test("the probe is whitelisted, survives the diag sanitizer, and is wired in bot.ts", async () => {
  assert.ok((DIAG_PROBES as readonly string[]).includes("vessel_history"));
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vh-"));
  const r = await vesselHistoryProbe({ mmsi: ASEAN, from: "2026-09-14", to: "2026-09-14" }, { baseDir: base, client: null });
  assert.deepEqual(sanitizeDiag(r), r);
  const bot = fs.readFileSync(path.join(here, "bot.ts"), "utf8");
  assert.match(bot, /case "vessel_history":[\s\S]{0,600}vesselHistoryProbe\(/);
});

// 2026-12-09 (lead review): the reader piped its source into gunzip with a bare .pipe(), which leaves the
// SOURCE with no error listener. A read failing mid-file was an uncaught exception, and on the server that
// restarts the container, the trading loop with it. Both failures now reject; the probe reports the day.
test("a corrupt day file or a read that fails mid-file rejects, never an uncaught error", async () => {
  const good = zlib.gzipSync(Buffer.from('{"i":"123456789","d":"2026-12-01","n":3}\n'.repeat(2000)));
  const want = new Set(["123456789"]);
  const corrupt = Buffer.concat([good.subarray(0, 200), Buffer.from("garbage-garbage-garbage"), good.subarray(260)]);
  await assert.rejects(scanGz(Readable.from([corrupt]), want, () => {}));
  const failing = new Readable({
    read() { this.push(good.subarray(0, 100)); process.nextTick(() => this.destroy(new Error("EIO: read failed"))); },
  });
  await assert.rejects(scanGz(failing, want, () => {}), /EIO: read failed/);
  // control: the same bytes intact are read to the end
  let rows = 0;
  assert.equal(await scanGz(Readable.from([good]), want, () => { rows += 1; }), 0);
  assert.equal(rows, 2000);
  // and the source keeps the guard: pipeline, never a bare .pipe() of the source
  const src = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "vesselHistory.ts"), "utf8");
  assert.ok(/pipeline\(stream, gunzip,/.test(src) && !/stream\.pipe\(/.test(src.replace(/\/\/.*$/gm, "")));
});

test("a local day file that fails mid-read is that day's error; the other days are still read", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vh-err-"));
  try {
    fs.mkdirSync(path.join(dir, "vessels_tracks"));
    const line = (d: string) => JSON.stringify({ i: "123456789", d, n: 4, t0: 1, t1: 2, bbox: [0, 0, 1, 1], pl: [[0, 0]] }) + "\n";
    fs.writeFileSync(path.join(dir, "vessels_tracks", "2026-12-01.jsonl.gz"), zlib.gzipSync(line("2026-12-01")));
    fs.writeFileSync(path.join(dir, "vessels_tracks", "2026-12-02.jsonl.gz"), Buffer.from("this is not gzip at all"));
    fs.writeFileSync(path.join(dir, "vessels_tracks", "2026-12-03.jsonl.gz"), zlib.gzipSync(line("2026-12-03")));
    const r = await vesselHistoryProbe({ mmsi: "123456789", from: "2026-12-01", to: "2026-12-03" }, { baseDir: dir, client: null }) as any;
    assert.deepEqual(r.days.error, ["2026-12-02"]);
    assert.equal(r.days.local, 2);
    assert.equal(r.vessels["123456789"].rows, 2);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
