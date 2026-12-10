// GDELT cursor [REPAIR] (2026-12-10): every 15-minute export is read, a 404
// is asked again later, a slot GDELT never published is recorded, https
// first with an http fallback only on a TLS failure, no event written twice,
// and the poller's heartbeat beats only on a poll that read GDELT.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { zipSync, strToU8 } from "fflate";
import {
  refreshGdeltCache, latestGdeltEvents, gdeltPollHeartbeat, loadGdeltCursor, saveGdeltCursor, slotIdent, slotsToAsk,
  advanceCursor, newestSlotFromLastUpdate, _resetGdeltCacheForTests,
  GDELT_SLOT_MS, GDELT_ABSENT_AFTER_MS, GDELT_MAX_BACKFILL_DAYS, type GdeltEvent,
} from "./gdeltEvents";
import { archiveRows } from "./freshnessTable";

const SLOT = GDELT_SLOT_MS;
const T0 = Date.parse("2026-12-10T10:45:00Z"); // the newest slot in most tests

/** A 61-column v2 Events row at Cushing (inside a tracked site's box). */
function row(id: string): string {
  const c = Array(61).fill("");
  c[0] = id; c[1] = "20261210"; c[26] = "145"; c[28] = "14"; c[30] = "-6.5"; c[31] = "12"; c[34] = "-3.2";
  c[56] = "35.95"; c[57] = "-96.76"; c[60] = `https://example.com/${id}`;
  return c.join("\t");
}
function zipOf(csv: string): ArrayBuffer {
  const z = zipSync({ "x.export.CSV": strToU8(csv) });
  return z.buffer.slice(z.byteOffset, z.byteOffset + z.byteLength) as ArrayBuffer;
}

interface Upstream { newest: number; files: Map<number, string | 404>; asked: string[]; tlsBroken?: boolean }
/** A fake GDELT: lastupdate.txt names `newest`; each slot answers its CSV or 404. */
function fakeGdelt(u: Upstream) {
  return async (url: string) => {
    u.asked.push(url);
    if (u.tlsBroken && url.startsWith("https://")) {
      const e = new Error("fetch failed") as Error & { cause?: unknown };
      e.cause = { code: "CERT_HAS_EXPIRED", message: "certificate has expired" };
      throw e;
    }
    if (url.endsWith("/gdeltv2/lastupdate.txt")) {
      const txt = `86655 abc http://data.gdeltproject.org/gdeltv2/${slotIdent(u.newest)}.export.CSV.zip\n`;
      return { ok: true, status: 200, url, text: async () => txt, arrayBuffer: async () => new ArrayBuffer(0) };
    }
    const m = /\/(\d{14})\.export\.CSV\.zip$/.exec(url);
    const slot = m ? Date.UTC(+m[1].slice(0, 4), +m[1].slice(4, 6) - 1, +m[1].slice(6, 8), +m[1].slice(8, 10), +m[1].slice(10, 12)) : NaN;
    const f = u.files.get(slot);
    if (f === undefined || f === 404) return { ok: false, status: 404, url, text: async () => "", arrayBuffer: async () => new ArrayBuffer(0) };
    return { ok: true, status: 200, url, text: async () => "", arrayBuffer: async () => zipOf(f) };
  };
}
const fast = { pauseMs: 0 };
const tmp = (n: string) => fs.mkdtempSync(path.join(os.tmpdir(), `gdc-${n}-`));
const archived = (base: string): GdeltEvent[] => {
  const dir = path.join(base, "gdelt");
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir).filter((f) => f.endsWith(".jsonl")).flatMap((f) =>
    fs.readFileSync(path.join(dir, f), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l) as GdeltEvent));
};
/** a cursor just behind `from` so the walk starts there (instead of 30 days back) */
const startAt = (base: string, from: number) => saveGdeltCursor({ cursor: from - SLOT, done: [], absent: [], updated_at: "" }, base);

beforeEach(() => _resetGdeltCacheForTests());

test("the cursor walk: newest first, then every slot after the cursor; a 404 in the middle is asked again and the cursor waits for it", async () => {
  const base = tmp("walk");
  const s = [0, 1, 2, 3, 4, 5].map((k) => T0 - (5 - k) * SLOT); // s[5] = newest
  const files = new Map<number, string | 404>(s.map((x, k) => [x, row(`E${k}`)]));
  files.set(s[2], 404);
  const u: Upstream = { newest: s[5], files, asked: [] };
  startAt(base, s[0]);
  await refreshGdeltCache(fakeGdelt(u) as never, T0 + 5 * 60_000, base, fast);
  const asked = u.asked.filter((x) => x.includes("export")).map((x) => x.slice(-29, -15));
  assert.deepEqual(asked, [s[5], s[0], s[1], s[2], s[3], s[4]].map(slotIdent), "the newest first, then oldest first");
  assert.ok(u.asked.every((x) => x.startsWith("https://")), "https first");
  assert.deepEqual(archived(base).map((e) => e.id).sort(), ["E0", "E1", "E3", "E4", "E5"]);
  let c = loadGdeltCursor(base)!;
  assert.equal(c.cursor, s[1], "the cursor stops before the slot that answered 404");
  assert.deepEqual(c.done, [s[3], s[4], s[5]]);
  // GDELT publishes the slot later: the next poll reads it and the cursor reaches the newest
  files.set(s[2], row("E2"));
  u.asked.length = 0;
  await refreshGdeltCache(fakeGdelt(u) as never, T0 + 20 * 60_000, base, fast);
  assert.deepEqual(u.asked.filter((x) => x.includes("export")).map((x) => x.slice(-29, -15)), [slotIdent(s[2])], "only the missing slot is asked");
  c = loadGdeltCursor(base)!;
  assert.equal(c.cursor, s[5]);
  assert.deepEqual(c.done, []);
  assert.deepEqual(archived(base).map((e) => e.id).sort(), ["E0", "E1", "E2", "E3", "E4", "E5"]);
});

test("rows carry the 15-min file's own time, live and backfilled alike, in the live schema; the window is the last 48 h, newest first", async () => {
  const base = tmp("rt");
  const old = T0 - 3 * 86_400_000; // three days back: backfill
  const files = new Map<number, string | 404>([[old, row("OLD")], [T0, row("NEW")]]);
  for (let s = old + SLOT; s < T0; s += SLOT) files.set(s, "");
  startAt(base, old);
  await refreshGdeltCache(fakeGdelt({ newest: T0, files, asked: [] }) as never, T0 + 60_000, base, { pauseMs: 0, maxFiles: 400 });
  const rows = archived(base);
  const byId = Object.fromEntries(rows.map((e) => [e.id, e]));
  assert.equal(byId.OLD.rt, new Date(old).toISOString());
  assert.equal(byId.NEW.rt, new Date(T0).toISOString());
  assert.deepEqual(Object.keys(byId.OLD).sort(), Object.keys(byId.NEW).sort(), "the same fields");
  const cache = latestGdeltEvents()!;
  assert.deepEqual(cache.events.map((e) => e.id), ["NEW"], "a 3-day-old backfilled row stays out of the 48 h window");
});

test("absent upstream: a slot still 404 six hours on, with a later slot read, is recorded (time, reason) and passed; younger, or with nothing later read, it waits", async () => {
  const base = tmp("absent");
  const gap = T0 - 7 * 3600_000; // older than the limit
  const young = T0 - 2 * 3600_000;
  const files = new Map<number, string | 404>();
  for (let s = gap - SLOT; s <= T0; s += SLOT) files.set(s, "");
  files.set(gap, 404);
  files.set(young, 404);
  startAt(base, gap - SLOT);
  await refreshGdeltCache(fakeGdelt({ newest: T0, files, asked: [] }) as never, T0 + 60_000, base, { pauseMs: 0, maxFiles: 100 });
  const c = loadGdeltCursor(base)!;
  assert.deepEqual(c.absent.map((a) => a.slot), [slotIdent(gap)]);
  assert.match(c.absent[0].reason, /^404 for 7 h while later files read$/);
  assert.equal(c.absent[0].recorded_at, new Date(T0 + 60_000).toISOString());
  assert.equal(c.cursor, young - SLOT, "passed the recorded gap, waits at the younger 404");
  assert.ok(GDELT_ABSENT_AFTER_MS === 6 * 3600_000);
  // every slot 404 (a transport problem, not a gap): nothing is recorded absent
  const base2 = tmp("absent-all404");
  startAt(base2, gap);
  await refreshGdeltCache(fakeGdelt({ newest: T0, files: new Map(), asked: [] }) as never, T0 + 60_000, base2, { pauseMs: 0, maxFiles: 100 });
  assert.deepEqual(loadGdeltCursor(base2)!.absent, []);
  assert.equal(loadGdeltCursor(base2)!.cursor, gap - SLOT, "the cursor does not move");
});

test("transport: https first; only a TLS failure falls back to http, and the line says which", async () => {
  const base = tmp("tls");
  const files = new Map<number, string | 404>([[T0, row("TLS1")]]);
  const u: Upstream = { newest: T0, files, asked: [], tlsBroken: true };
  startAt(base, T0);
  const logs: string[] = [];
  const orig = console.error;
  console.error = (...a: unknown[]) => { logs.push(a.map(String).join(" ")); };
  try {
    await refreshGdeltCache(fakeGdelt(u) as never, T0 + 60_000, base, fast);
  } finally { console.error = orig; }
  assert.deepEqual(u.asked.map((x) => x.split("://")[0]), ["https", "http", "https", "http"]);
  assert.deepEqual(archived(base).map((e) => e.id), ["TLS1"]);
  assert.ok(logs.some((l) => /https TLS handshake failed for \/gdeltv2\/lastupdate\.txt .*asking over http/.test(l)));
  // a 404 is not a TLS failure: no http retry, and the line names asked/final/status/slot
  const base2 = tmp("tls404");
  startAt(base2, T0);
  const u2: Upstream = { newest: T0, files: new Map([[T0, 404]]), asked: [] };
  const logs2: string[] = [];
  console.error = (...a: unknown[]) => { logs2.push(a.map(String).join(" ")); };
  try {
    await refreshGdeltCache(fakeGdelt(u2) as never, T0 + 60_000, base2, fast);
  } finally { console.error = orig; }
  assert.ok(u2.asked.every((x) => x.startsWith("https://")));
  assert.ok(logs2.some((l) => l.includes(`gdelt export slot ${slotIdent(T0)}: asked https://data.gdeltproject.org/gdeltv2/${slotIdent(T0)}.export.CSV.zip, final https://data.gdeltproject.org/gdeltv2/${slotIdent(T0)}.export.CSV.zip, status 404 over https`)), logs2.join("\n"));
});

test("no double write: a slot read twice (cursor lost, or a restart) writes its events once", async () => {
  const base = tmp("dup");
  const files = new Map<number, string | 404>([[T0 - SLOT, row("D1")], [T0, row("D2")]]);
  startAt(base, T0 - SLOT);
  await refreshGdeltCache(fakeGdelt({ newest: T0, files, asked: [] }) as never, T0 + 60_000, base, fast);
  assert.equal(archived(base).length, 2);
  // the cursor file is lost AND the process restarts: the same slots are read again
  fs.rmSync(path.join(base, "gdelt", "_cursor.json"));
  _resetGdeltCacheForTests();
  startAt(base, T0 - SLOT);
  await refreshGdeltCache(fakeGdelt({ newest: T0, files, asked: [] }) as never, T0 + 120_000, base, fast);
  assert.deepEqual(archived(base).map((e) => e.id).sort(), ["D1", "D2"], "each event once");
});

test("the heartbeat beats only on a poll that read GDELT; the catch-up state is in its note", async () => {
  const base = tmp("hb");
  startAt(base, T0 - 10 * SLOT);
  // lastupdate fails: no beat
  await refreshGdeltCache((async () => { throw new Error("unreachable"); }) as never, T0, base, fast);
  assert.equal(gdeltPollHeartbeat().lastOkMs, null);
  // every export 404: no beat
  await refreshGdeltCache(fakeGdelt({ newest: T0, files: new Map(), asked: [] }) as never, T0 + 60_000, base, fast);
  assert.equal(gdeltPollHeartbeat().lastOkMs, null);
  // the newest reads, the backlog waits: a beat, and the note says how far behind
  const files = new Map<number, string | 404>([[T0, ""]]);
  await refreshGdeltCache(fakeGdelt({ newest: T0, files, asked: [] }) as never, T0 + 120_000, base, { pauseMs: 0, maxFiles: 1 });
  const hb = gdeltPollHeartbeat();
  assert.equal(hb.lastOkMs, T0 + 120_000);
  assert.equal(hb.standing, "catching up: 10 slots behind");
  const [r] = archiveRows([{ stream: "gdelt", age_hours: 3.4, newest_file: "x" }], T0 + 130_000, { gdelt: hb });
  assert.equal(r.status, "fresh");
  assert.match(String(r.note), /^writes only when an unrest event falls near a tracked site; judged on its poller's last success; last polled 10:47 UTC; catching up: 10 slots behind$/);
  // the production reading of 2026-12-10 10:50Z: last success 09:22Z -> stale, not late
  const prod = archiveRows([{ stream: "gdelt", age_hours: 3.4, newest_file: "x" }], Date.parse("2026-12-10T10:50:15Z"),
    { gdelt: { lastOkMs: Date.parse("2026-12-10T09:22:59Z"), bootMs: Date.parse("2026-12-10T05:00:00Z"), pollEveryMs: 15 * 60_000, standing: null } })[0];
  assert.equal(prod.status, "stale");
});

test("CONTROL: the newest-only poller (main before this change) loses a window that answered 404; the cursor reads it later", async () => {
  const s1 = T0 - SLOT;
  const files = new Map<number, string | 404>([[s1, 404]]);
  // main's poller, reconstructed: each poll reads only the newest slot lastupdate names
  const oldLost: string[] = [];
  const oldPoll = async (newest: number) => { if (files.get(newest) === 404) oldLost.push(slotIdent(newest)); };
  await oldPoll(s1);
  files.set(s1, row("LATE"));
  files.set(T0, row("NEXT"));
  await oldPoll(T0); // the next poll moved on: s1 is never asked again
  assert.deepEqual(oldLost, [slotIdent(s1)]);
  // this poller: the same two polls
  const base = tmp("control");
  startAt(base, s1);
  files.set(s1, 404);
  await refreshGdeltCache(fakeGdelt({ newest: s1, files, asked: [] }) as never, s1 + 5 * 60_000, base, fast);
  files.set(s1, row("LATE"));
  await refreshGdeltCache(fakeGdelt({ newest: T0, files, asked: [] }) as never, T0 + 5 * 60_000, base, fast);
  assert.deepEqual(archived(base).map((e) => e.id).sort(), ["LATE", "NEXT"], "the window that answered 404 is read later");
});

test("pure helpers: slot idents, lastupdate parsing, the ask list and cursor advance; a first run starts 30 days back", () => {
  assert.equal(slotIdent(T0), "20261210104500");
  assert.equal(newestSlotFromLastUpdate(`1 a http://data.gdeltproject.org/gdeltv2/20261210104500.export.CSV.zip\n2 b x.mentions.CSV.zip`), T0);
  const c = { cursor: T0 - 4 * SLOT, done: [T0 - 2 * SLOT], absent: [], updated_at: "" };
  assert.deepEqual(slotsToAsk(c, T0, 10), [T0, T0 - 3 * SLOT, T0 - SLOT]);
  assert.deepEqual(slotsToAsk(c, T0, 2), [T0, T0 - 3 * SLOT]);
  assert.deepEqual(advanceCursor({ ...c, done: [T0 - 3 * SLOT, T0 - 2 * SLOT, T0] }).cursor, T0 - 2 * SLOT);
  assert.equal(GDELT_MAX_BACKFILL_DAYS, 30);
});
