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
