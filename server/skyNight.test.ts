/**
 * skyNight.test.ts: the nightly recorded-sky step: off unless asked for, when it
 * runs and when it leaves the night alone, what it may delete, where it stops, and
 * a fading day filled from its second copy.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { BOT_JOBS, END_BELOW_MB, NEED_FREE_MB, RESUME_MS, NIGHT_AGAIN_MS, SKY_NIGHT_JOB, SKY_TICK_MS, STOPPED_BY_US, bootSkyNight, DAYS_A_NIGHT, chooseNight, inSkyNightWindow, runChild, runNight, skyNightEnabled, type NightDeps } from "./skyNight";
import { HEARTBEAT_FILENAME, JOB_REGISTRY, createHeartbeatStore, readHeartbeatFile, type JobRun } from "./jobHeartbeat";
import { OTHER_BYTES, ROOM_BYTES, STOP_AT_BYTES, planNight, runDay, type DayResult } from "./skyNightJob";
import { DAY_SLOTS, countSlots, fadedWindows, heldTrace, holdTrace, mergeCopies, mergeTraces } from "./skyFill";
import { buildDay } from "./skyBuild";
import { PastSky, type FetchLike } from "./pastSky";
import { SkyStore, localSource } from "./skyStore";
import type { MemoryCeiling } from "./memoryCeiling";
import { createR2Client, type R2Client, type R2ListObject } from "./r2Client";
import type { SourceTrace } from "./skyDay";

const mem = (free: number | null): MemoryCeiling => ({ heapLimitMB: 4000, cgroupLimitMB: 22_000, cgroupUsageMB: free == null ? null : 22_000 - free, cgroupSource: "v2", cgroupHeadroomMB: free });
const AT = Date.parse("2026-12-29T06:00:00Z"); // 01:00 in New York
const run = (startedAt: number, status?: JobRun["status"]): JobRun => (status ? { startedAt, finishedAt: startedAt + 1000, status } : { startedAt });

test("off unless SKY_NIGHT is 1, and off sets no timer", () => {
  for (const v of [undefined, "", "0", "true", "yes"]) assert.equal(skyNightEnabled({ SKY_NIGHT: v }), false);
  assert.equal(skyNightEnabled({ SKY_NIGHT: "1" }), true);
  const real = globalThis.setInterval;
  let set = 0;
  globalThis.setInterval = ((...a: Parameters<typeof real>) => { set++; return real(...a); }) as typeof real;
  try { bootSkyNight({}); } finally { globalThis.setInterval = real; }
  assert.equal(set, 0);
  const spec = JOB_REGISTRY.find((j) => j.id === SKY_NIGHT_JOB);
  assert.equal(spec?.enabledWhen?.({}), false, "and the job watch does not expect it");
});

test("the night: 00:10 to 03:00 in New York, summer and winter, never while the markets or the scan are on", () => {
  for (const [t, open] of [["2026-12-29T05:09:00Z", false], ["2026-12-29T05:10:00Z", true], ["2026-12-29T07:59:00Z", true], ["2026-12-29T08:00:00Z", false], ["2026-07-01T04:10:00Z", true], ["2026-07-01T07:00:00Z", false], ["2026-12-29T15:00:00Z", false]] as const) assert.equal(inSkyNightWindow(Date.parse(t)), open, t);
  assert.equal(chooseNight(Date.parse("2026-12-29T15:00:00Z"), {}, mem(9000), 500).do, "idle");
  assert.equal(chooseNight(AT, {}, mem(9000), 500).do, "run");
});

test("it waits while any of the bot's jobs is running, and for memory", () => {
  for (const id of BOT_JOBS) {
    assert.ok(JOB_REGISTRY.some((j) => j.id === id), `${id} is a real job`);
    assert.equal(chooseNight(AT, { [id]: [run(AT - 60_000)] }, mem(9000), 500).do, "wait", id);
    assert.equal(chooseNight(AT, { [id]: [run(AT - 60_000, "ok")] }, mem(9000), 500).do, "run", id);
  }
  assert.equal(chooseNight(AT, {}, mem(NEED_FREE_MB - 1), 500).do, "wait");
  assert.equal(chooseNight(AT, {}, mem(null), 500).do, "wait", "unreadable is not enough");
  assert.equal(chooseNight(AT, {}, mem(9000), 3900).do, "wait", "the server's own heap near its limit");
});

test("once a night; a failed run comes round again half an hour later, one that ended with the server only once", () => {
  const J = (...r: JobRun[]) => ({ [SKY_NIGHT_JOB]: r });
  assert.equal(chooseNight(AT, J(run(AT - 20 * 3600_000, "ok")), mem(9000), 500).do, "run", "last night's");
  assert.equal(chooseNight(AT, J(run(AT - 1800_000, "ok")), mem(9000), 500).do, "idle");
  assert.equal(chooseNight(AT, J(run(Date.parse("2026-12-29T05:11:24Z"), "skipped")), mem(9000), 500).do, "run", "the first night's empty run");
  assert.equal(chooseNight(AT, J(run(AT - 60_000)), mem(9000), 500).do, "idle", "still running");
  assert.equal(chooseNight(AT, J(run(AT - NIGHT_AGAIN_MS + 60_000, "error")), mem(9000), 500).do, "idle", "not at once");
  assert.equal(chooseNight(AT, J(run(AT - NIGHT_AGAIN_MS - 60_000, "error")), mem(9000), 500).do, "run");
  assert.equal(chooseNight(AT + 3600_000, J(...[0.8, 1.9, 2.9].map((k) => run(AT - 1200_000 + k * 1200_000, "error"))), mem(9000), 500).do, "idle", "the last one was 22 minutes ago");
  assert.equal(chooseNight(AT + 3600_000, J(...[0.8, 1.2, 2.4].map((k) => run(AT - 1200_000 + k * 1200_000, "error"))), mem(9000), 500).do, "run", "a third time, for as long as the night is open");
});

/** the job log as the next start reads it, after `ends`: how each run of the night ended */
function log(...ends: Array<"release" | "crash" | "error" | "ok">): Record<string, JobRun[]> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "skyb-")), file = path.join(dir, HEARTBEAT_FILENAME);
  ends.forEach((e, k) => {
    const s = createHeartbeatStore(file, () => AT - (ends.length - k) * 600_000); // a server of its own
    s.beat(SKY_NIGHT_JOB, "start");
    if (e === "release") s.noteError(SKY_NIGHT_JOB, STOPPED_BY_US);
    else if (e !== "crash") s.beat(SKY_NIGHT_JOB, "finish", e, e === "error" ? `the archive said: ${STOPPED_BY_US}` : "6 days");
  });
  const jobs = createHeartbeatStore(file, () => AT).snapshot().jobs;
  fs.rmSync(dir, { recursive: true, force: true });
  return jobs;
}
test("a run cut by our own release is not a try, however often; one that crashed or failed still is", () => {
  const does = (...ends: Parameters<typeof log>) => chooseNight(AT, log(...ends), mem(9000), 500).do;
  assert.equal(does("release"), "run");
  assert.equal(does("release", "release", "release", "release"), "run");
  assert.equal(does("error", "release", "release", "release"), "run", "a failure 40 minutes ago");
  assert.equal(does("crash", "release", "release", "release"), "run", "one crash");
  assert.equal(does("error", "release", "error"), "idle", "it waits after the failure, whatever came between");
  assert.equal(does("crash", "crash", "release", "release", "release"), "idle", "a run that takes the server down with it does not go round for ever");
  assert.equal(does("release", "ok"), "idle", "the night was finished after it");
  assert.equal(does("release", "ok", "release"), "idle");
  assert.equal(chooseNight(Date.parse("2026-12-29T08:01:00Z"), log("release"), mem(9000), 500).do, "idle", "never past 03:00");
  assert.equal(chooseNight(AT, { ...log("release"), tier2_scan: [run(AT - 60_000)] }, mem(9000), 500).do, "wait", "and it still waits for the bot");
  assert.ok(RESUME_MS < SKY_TICK_MS);
});
test("for real: three releases in a row stop the server in the middle of a day, and each new start goes on", { skip: process.platform === "win32" }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "skyr-")), file = path.join(dir, HEARTBEAT_FILENAME);
  fs.writeFileSync(path.join(dir, "nice"), "#!/bin/sh\nexec /bin/sleep 5\n", { mode: 0o755 }); // stands in for the day being made
  const server = `
    const real = Date.now, shift = ${AT} - real(), wait = globalThis.setTimeout;
    Date.now = () => real() + shift;
    globalThis.setTimeout = (f, ms, ...a) => wait(f, ms === ${RESUME_MS} ? 20 : ms, ...a);
    process.on("SIGTERM", () => { wait(() => process.exit(0), 100); }); // bot.ts: ends after its own network call
    const { bootSkyNight } = await import(${JSON.stringify(path.resolve("server/skyNight.ts"))});
    bootSkyNight({ SKY_NIGHT: "1" }, () => (${JSON.stringify(mem(9000))}));
    setInterval(() => {}, 1000);`;
  const runs = () => readHeartbeatFile(file).jobs[SKY_NIGHT_JOB] ?? [];
  try {
    for (let n = 1; n <= 3; n++) {
      const s = spawn(process.execPath, ["--import", "tsx", "--input-type=module", "-e", server], { env: { ...process.env, PATH: dir, DATA_DIR: dir }, stdio: "inherit" });
      const gone = new Promise((ok) => s.on("exit", ok));
      for (let k = 0; k < 300 && !(runs().length === n && runs().at(-1)?.finishedAt === undefined); k++) await new Promise((ok) => setTimeout(ok, 50));
      assert.equal(runs().length, n, "a new run after each start");
      s.kill("SIGTERM");
      assert.equal(await gone, 0);
      assert.equal(runs().at(-1)?.finishedAt, undefined, "left open, with its mark");
      assert.equal(runs().at(-1)?.notedError, STOPPED_BY_US);
    }
    assert.deepEqual(runs().slice(0, 2).map((r) => r.status), ["error", "error"], "closed by the next start");
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

const DAY = 86_400_000, name = (k: number) => `sky/${new Date(AT - k * DAY).toISOString().slice(0, 10)}.sky`;
test("it deletes its own day files older than 30 days and nothing else", () => {
  const other = ["archive/aircraft/2026-10-01/00.jsonl.gz", "sky/readme.txt", "sky/2026-10-01.sky.part", "skyx/2026-10-01.sky", "old/sky/2026-10-01.sky", "permanent/sky/2026-10-01.sky"];
  const p = planNight([...[1, 2, 3, 29, 30, 31, 60].map((k) => ({ key: name(k), size: 1e8 })), ...other.map((key) => ({ key, size: 1e8 }))], AT, [], 7e8);
  assert.deepEqual(p.drop, [name(31), name(60)]);
  assert.equal(p.used, OTHER_BYTES + 18e8, "what goes no longer counts, all the rest does");
  assert.equal(p.make, name(4).slice(4, 14), "the newest one missing");
  assert.equal(p.more, true);
});
test("missing days are filled newest first, back to 29 days; one already tried tonight is passed over", () => {
  const d = (k: number) => name(k).slice(4, 14), have = (from: number) => Array.from({ length: 30 }, (_, k) => k + 1).filter((k) => k >= from).map((k) => ({ key: name(k), size: 1 }));
  assert.equal(planNight([], AT).make, d(1));
  assert.equal(planNight([], AT, [d(1), d(2)]).make, d(3));
  assert.deepEqual([planNight(have(2), AT).make, planNight(have(2), AT).more], [d(1), false], "once full, yesterday only");
  assert.equal(planNight(have(1), AT).make, null);
  assert.equal(planNight([], AT, Array.from({ length: 29 }, (_, k) => d(k + 1))).make, null, "never one that tomorrow would delete");
});

function bucket(have: Array<[string, number]>, o: { short?: boolean; cut?: boolean } = {}) {
  const at = new Map(have), log: string[] = [];
  const c = {
    configured: true,
    listObjects: async (prefix: string) => { log.push(`list ${prefix || "all"}`); return { ok: true, objects: Array.from(at, ([key, size]) => ({ key, size }) as R2ListObject).filter((x) => x.key.startsWith(prefix)), prefixes: [], truncated: !prefix && !!o.cut, pages: 1 }; },
    putObject: async (k: string, b: Buffer) => { log.push(`put ${k}`); at.set(k, b.length - (o.short ? 1 : 0)); return { ok: true }; },
    headObject: async (k: string) => ({ ok: true, exists: at.has(k), size: at.get(k) }),
    deleteObjects: async (ks: string[]) => { ks.forEach((k) => { log.push(`del ${k}`); at.delete(k); }); return { ok: true, requested: ks.length, errors: [] }; },
    deleteObject: async (k: string) => { log.push(`del ${k}`); at.delete(k); return { ok: true }; },
  };
  return { client: c as unknown as R2Client, log, at };
}
const allBut = (...out: number[]): Array<[string, number]> => Array.from({ length: 30 }, (_, k) => k + 1).filter((k) => !out.includes(k)).map((k) => [name(k), 5]);
const made = (async (day: string) => ({ file: [Buffer.alloc(700), Buffer.alloc(300)], bytes: 1000, summary: { day, aircraft: 5, flights: 1, unreadable: 0, source_fixes: 9, filled: [], still_thin: [], file_mb: 0, seconds: 1, peak_rss_mb: 1 } })) as typeof buildDay;

test("a day: old one out, yesterday in and checked", async () => {
  const b = bucket([...allBut(1), [name(40), 5], ["archive/x", 5]]);
  const r = await runDay(b.client, { nowMs: AT, build: made });
  assert.equal(r.status, "ok");
  assert.deepEqual(b.log, ["list sky/", "list all", `del ${name(40)}`, `put ${name(1)}`]);
  assert.match(r.line, /1 other files hold 0\.00 GB/);
  assert.equal(r.rest, 5);
  const again = bucket(allBut(1)); // the night's next day: told what the first one counted
  assert.equal((await runDay(again.client, { nowMs: AT, rest: 5, build: made })).status, "ok");
  assert.deepEqual(again.log, ["list sky/", `put ${name(1)}`]);
  assert.ok(!r.line.includes("\n") && /2026-12-28 stored/.test(r.line) && /1 older than 30 days removed/.test(r.line), r.line);
});
test("near 10 GB it stops on its own, before the day is even read", async () => {
  const b = bucket([["archive/x", STOP_AT_BYTES - OTHER_BYTES - 1e8]]);
  const r = await runDay(b.client, { nowMs: AT, build: async () => assert.fail("read") });
  assert.equal(r.status, "skipped");
  assert.deepEqual(b.log, ["list sky/", "list all"]);
  assert.match(r.line, /of 10 GB/);
  assert.equal((await runDay(bucket([]).client, { nowMs: AT, rest: STOP_AT_BYTES - OTHER_BYTES - 1e8, build: async () => assert.fail("read") })).status, "skipped", "told what the rest holds, it still counts it");
});
test("full: the oldest day makes room for the newest, never the other way round", async () => {
  const d = (k: number) => name(k).slice(4, 14), MB = 1e6, held = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, k) => ({ key: name(from + k), size: 121 * MB }));
  const restFor = (n: number, spare: number) => STOP_AT_BYTES - OTHER_BYTES - n * 121 * MB - spare;
  const p = planNight(held(2, 23), AT, [], restFor(22, 40 * MB));
  assert.deepEqual([p.make, p.give, p.stop, p.full], [d(1), [name(23)], null, false], "161 MB free with the oldest gone");
  assert.ok(p.used + ROOM_BYTES <= STOP_AT_BYTES);
  assert.deepEqual(planNight(held(2, 23), AT, [], restFor(22, 20 * MB)).give, [name(23), name(22)], "as many as it takes");
  const all = planNight(held(1, 22), AT, [], restFor(22, 200 * MB));
  assert.deepEqual([all.make, all.give, all.full, all.stop], [null, [], true, null], "room for one more, but that one would go again tomorrow");
  assert.equal(planNight(held(1, 22), AT, [], restFor(22, 320 * MB)).make, d(23));
  assert.deepEqual(planNight([...held(1, 4), ...held(6, 23)], AT, [], restFor(22, 0)).give, [name(23), name(22)], "a gap is newer than the oldest too");
  const none = planNight([], AT, [], restFor(0, 100 * MB));
  assert.deepEqual([none.make, !!none.stop, none.full], [null, true, false], "no room at all is a fault");
  // sixty nights at the limit, the rest growing by 14 MB a day: yesterday is always in, the bucket never passes the stop, one day is made a night
  let days = held(1, 23), rest = restFor(23, 100 * MB), made = 0;
  for (let n = 1; n <= 60; n++) {
    const now = AT + n * DAY;
    rest += 14 * MB;
    for (const tried: string[] = []; ;) {
      const q = planNight(days, now, tried, rest);
      days = days.filter((x) => !q.drop.includes(x.key) && !(q.make && q.give.includes(x.key)));
      if (!q.make) { assert.equal(q.stop, null); break; }
      const size = (90 + ((n * 37) % 50)) * MB;
      days.push({ key: `sky/${q.make}.sky`, size }); tried.push(q.make); made++;
      assert.ok(OTHER_BYTES + rest + days.reduce((s, x) => s + x.size, 0) <= STOP_AT_BYTES, `night ${n}`);
    }
    const have = days.map((x) => x.key.slice(4, 14)).sort();
    assert.equal(have.at(-1), new Date(now - DAY).toISOString().slice(0, 10), `night ${n}`);
    assert.equal(Date.parse(have.at(-1) as string) - Date.parse(have[0]), (have.length - 1) * DAY, "no gap");
  }
  assert.ok(made <= 66, `${made} days made in 60 nights`);
  assert.ok(days.length >= 14, `${days.length} days held at the end`);
});
test("room is made only once the new day is there, and never when it could not be", async () => {
  const have = allBut(1, 24, 25, 26, 27, 28, 29, 30).map(([k]) => [k, 121e6] as [string, number]), rest = STOP_AT_BYTES - OTHER_BYTES - have.length * 121e6 - 40e6;
  const b = bucket(have), r = await runDay(b.client, { nowMs: AT, rest, build: made });
  assert.equal(r.status, "ok");
  assert.deepEqual(b.log, ["list sky/", `del ${name(23)}`, `put ${name(1)}`]);
  assert.match(r.line, /2026-12-06 made room/);
  const c = bucket(have);
  assert.equal((await runDay(c.client, { nowMs: AT, rest, build: async () => null })).status, "skipped");
  assert.deepEqual(c.log, ["list sky/"], "yesterday is not out yet: nothing goes");
  const f = bucket([[name(1), 121e6], ...have]), full = await runDay(f.client, { nowMs: AT, rest, build: async () => assert.fail("read") });
  assert.equal(full.status, "ok");
  assert.match(full.line, /the newest 23 days are stored and fill the room/);
});
test("a bucket that cannot be counted to the end is a failure, not a quiet night", async () => {
  const b = bucket([[name(40), 5], ["archive/x", 5]], { cut: true }), r = await runDay(b.client, { nowMs: AT, build: async () => assert.fail("read") });
  assert.equal(r.status, "error");
  assert.deepEqual(b.log, ["list sky/", "list all"], "and nothing was touched");
});
test("the bucket at its real size, over the real client: 131,000 files, 1,000 names a page", async () => {
  const files = [...Array.from({ length: 128_000 }, (_, k) => [`aero/sectional/2026-10-29/9/${k >> 8}/${k & 255}`, 20_000] as const), ...Array.from({ length: 2_995 }, (_, k) => [`archive/${k}.gz`, 1_200_000] as const), [name(3), 139_000_000] as const, [name(35), 139_000_000] as const].sort((a, b) => (a[0] < b[0] ? -1 : 1));
  const calls: string[] = [], put = new Map<string, number>();
  const s3: FetchLike = async (url, init) => {
    const u = new URL(url), q = u.searchParams, method = (init as RequestInit).method ?? "GET", key = decodeURIComponent(u.pathname).replace(/^\/b\//, "");
    if (method === "PUT") { put.set(key, (init as unknown as { body: Buffer }).body.length); calls.push(`put ${key}`); return new Response(null, { status: 200 }); }
    if (method === "HEAD") return new Response(null, { status: 200, headers: { "content-length": String(put.get(key)) } });
    if (method === "POST") { calls.push("delete"); return new Response("<DeleteResult></DeleteResult>", { status: 200 }); }
    const of = files.filter((f) => f[0].startsWith(q.get("prefix") ?? "")), from = Number(q.get("continuation-token") ?? 0), page = of.slice(from, from + 1000), more = from + 1000 < of.length;
    calls.push(`page ${q.get("prefix")}`);
    return new Response(`<ListBucketResult><IsTruncated>${more}</IsTruncated>${more ? `<NextContinuationToken>${from + 1000}</NextContinuationToken>` : ""}${page.map((f) => `<Contents><Key>${f[0]}</Key><LastModified>2026-12-01T00:00:00.000Z</LastModified><ETag>&quot;0123456789abcdef0123456789abcdef&quot;</ETag><Size>${f[1]}</Size></Contents>`).join("")}</ListBucketResult>`, { status: 200 });
  };
  const client = createR2Client({ accountId: "a", accessKeyId: "k", secretAccessKey: "s", bucket: "b", host: "r2.test" }, { fetchImpl: s3 as unknown as typeof fetch });
  const r = await runDay(client, { nowMs: AT, build: made });
  assert.equal(r.status, "ok", r.line);
  assert.equal(calls.filter((c) => c === "page ").length, 131, "every page, to the last");
  assert.equal(r.rest, 128_000 * 20_000 + 2_995 * 1_200_000);
  assert.match(r.line, /130995 other files hold 6\.15 GB, 1 older than 30 days removed/);
  assert.match(r.line, /storage 7\.8 of 10 GB/);
  assert.deepEqual(calls.filter((c) => !c.startsWith("page")), ["delete", `put ${name(1)}`]);
});
test("a day that did not arrive whole is taken back; an unpublished one is left for the next night", async () => {
  const b = bucket([], { short: true }), r = await runDay(b.client, { nowMs: AT, build: made });
  assert.equal(r.status, "error");
  assert.equal(b.at.size, 0);
  const n = await runDay(bucket([]).client, { nowMs: AT, build: async () => null });
  assert.equal(n.status, "skipped");
  assert.match(n.line, /not published/);
  assert.deepEqual([n.day, n.more], [name(1).slice(4, 14), true], "and the night goes on to the next");
  assert.equal((await runDay({ configured: false } as R2Client, { nowMs: AT })).status, "skipped");
});

function night(o: { days: number; fails?: (n: number) => boolean; unpublished?: number; busyFor?: number; closesAfter?: number; stop?: number }) {
  const runs: string[][] = [];
  let waits = 0, looks = 0;
  const d: NightDeps = {
    run: async (tried, rest): Promise<DayResult> => {
      const n = runs.push([...tried]) - 1, at = { day: `d${n}`, more: n + 1 < o.days, rest: 77 };
      assert.equal(rest, n ? 77 : undefined, "counted once a night");
      if (o.unpublished === n) return { ...at, status: "skipped", line: `d${n} is not published` };
      if (o.stop === n) return { status: "skipped", line: "full" };
      return o.fails?.(n) ? { ...at, status: "error", line: `d${n} failed` } : { ...at, stored: true, status: "ok", line: `d${n} stored` };
    },
    notNow: () => (looks++ < (o.busyFor ?? 0) ? "the bot was busy" : null),
    open: () => runs.length < (o.closesAfter ?? 99) && waits < 50,
    wait: async () => { waits++; },
  };
  return { d, runs, waits: () => waits };
}
test("a night fills up to six days, one process each, and says it in one line", async () => {
  const a = night({ days: 29 }), r = await runNight(a.d);
  assert.equal(a.runs.length, DAYS_A_NIGHT);
  assert.deepEqual(a.runs[2], ["d0", "d1"], "each is told what the night has already been at");
  assert.equal(r.status, "ok");
  assert.ok(r.line.startsWith("6 days; d0 stored; ") && !r.line.includes("\n"));
  const one = night({ days: 1 });
  assert.equal((await runNight(one.d)).line, "d0 stored");
  assert.equal(one.runs.length, 1);
});
test("between two days it waits for the bot and for memory, and stops at 03:00", async () => {
  const a = night({ days: 3, busyFor: 4 });
  assert.equal((await runNight(a.d)).status, "ok");
  assert.deepEqual([a.waits(), a.runs.length], [4, 3]);
  const b = night({ days: 6, busyFor: 999 }), r = await runNight(b.d);
  assert.equal(b.runs.length, 1);
  assert.match(r.line, /stopped at 03:00: the bot was busy/);
  assert.equal((await runNight(night({ days: 6, closesAfter: 2 }).d)).line, "2 days; d0 stored; d1 stored; stopped at 03:00");
});
test("a failed day is passed over once; a second failure or a full bucket ends the night", async () => {
  const a = night({ days: 4, fails: (n) => n === 1 });
  assert.equal((await runNight(a.d)).status, "ok");
  assert.equal(a.runs.length, 4);
  const b = night({ days: 6, fails: () => true });
  assert.equal((await runNight(b.d)).status, "error");
  assert.equal(b.runs.length, 2);
  const c = night({ days: 6, stop: 1 });
  assert.equal((await runNight(c.d)).line, "d0 stored; full");
  assert.equal((await runNight(night({ days: 6, stop: 0 }).d)).status, "error", "nothing stored: it shows, and is looked at again");
});
test("a night is done only with its newest day in", async () => {
  const s = async (o: Parameters<typeof night>[0]) => (await runNight(night(o).d)).status;
  assert.equal(await s({ days: 3, unpublished: 0 }), "error", "yesterday is not out yet: the older ones are stored, and it comes round again");
  assert.equal(await s({ days: 3, fails: (n) => n === 0 }), "error");
  assert.equal(await s({ days: 1, unpublished: 0 }), "error");
  assert.equal(await s({ days: 3, unpublished: 2 }), "ok", "an old day the archive does not have is no fault of the night");
  assert.equal((await runNight({ ...night({ days: 1 }).d, run: async () => ({ status: "ok", line: "every day is stored" }) })).status, "ok");
});

const child = (code: string) => () => spawn(process.execPath, ["-e", code], { stdio: ["ignore", "inherit", "inherit", "ipc"] });
test("the process: its answer comes back; too slow, short of memory, or crashed, it is ended and said", async () => {
  assert.deepEqual(await runChild({ start: child(`process.send({status:"ok",line:"x"})`), mem: () => mem(9000) }), { status: "ok", line: "x" });
  assert.match((await runChild({ start: child("setInterval(()=>{},1e3)"), mem: () => mem(9000), killAfterMs: 300 })).line, /too long/);
  assert.match((await runChild({ start: child("setInterval(()=>{},1e3)"), mem: () => mem(END_BELOW_MB - 1), watchMs: 50 })).line, /memory/);
  assert.match((await runChild({ start: child("process.exit(3)"), mem: () => mem(9000) })).line, /without an answer \(3\)/);
  assert.match((await runChild({ start: () => spawn("/no/such/program"), mem: () => mem(9000) })).line, /could not start/);
});

// ── a fading day ──────────────────────────────────────────────────────────
const T0 = Date.parse("2026-12-18T00:00:00Z") / 1000;
test("a fading evening is found; an ordinary night's low is not", () => {
  const day = Array.from({ length: DAY_SLOTS }, (_, k) => (k > 30 && k < 60 ? 50 : 100));
  assert.deepEqual(fadedWindows(day), []);
  assert.deepEqual(fadedWindows(new Array(DAY_SLOTS).fill(0)), []);
  const bad = day.map((n, k) => (k >= 138 ? 9 : k === 137 ? 60 : n));
  assert.deepEqual(fadedWindows(bad), [[126 * 600, 86_400]]);
  assert.deepEqual(fadedWindows(day.map((n, k) => (k === 3 || k === 4 ? 0 : n))), [[0, 17 * 600]]);
  const n = new Array(DAY_SLOTS).fill(0);
  countSlots(n, [T0 - 5, T0 + 1, T0 + 2, T0 + 700, T0 + 86_400], T0);
  assert.deepEqual(n.slice(0, 3), [1, 1, 0]);
});
const fx = (s: number, la: number, c = "AAL1"): SourceTrace["fixes"][number] => ({ t: T0 + s, la, lo: -80, alt: 30_000, c });
test("the second copy fills the thin stretch only, and never doubles a moment", () => {
  const a = [fx(100, 1), fx(110, 2), fx(500, 5)], b = [fx(50, 0), fx(110.5, 2.1), fx(300, 3, ""), fx(499, 4.9), fx(700, 9)];
  assert.deepEqual(mergeCopies(a, b, T0, [[100, 600]]).map((f) => f.la), [1, 2, 3, 5]);
  assert.equal(mergeCopies(a, b, T0, [[100, 600]])[2].c, "AAL1", "the callsign in force carries on");
  const tr: SourceTrace = { hex: "~a1b2c3", rg: "", ty: "", flags: 1, fixes: [fx(50, 0), { ...fx(300.25, -33.123456), alt: "ground" }, { ...fx(310, 3, "B"), alt: null }, { ...fx(320, 3, "B"), alt: -75 }] };
  const back = heldTrace(holdTrace(tr, T0, [[100, 600]]) as NonNullable<ReturnType<typeof holdTrace>>, T0);
  assert.deepEqual(back, { ...tr, fixes: tr.fixes.slice(1) });
  assert.equal(holdTrace(tr, T0, [[400, 600]]), null);
  assert.equal(mergeTraces(null, tr, T0, [[100, 600]])?.fixes.length, 3);
  assert.equal(mergeTraces(tr, null, T0, [[100, 600]]), tr);
});

/** a published copy: `n` planes on straight ways, each heard until `end` */
function tarOf(n: number, from: number, end: number, first: number): Buffer {
  const out: Buffer[] = [];
  for (let k = 0; k < n; k++) {
    const hex = (first + k).toString(16).padStart(6, "0"), trace: unknown[] = [];
    for (let s = from; s < end; s += 300) trace.push([s, 30 + s / 10_000, -80 + (k % 40) / 10, 30_000, 400, 0, 0, 0, { flight: "AAL12" }]);
    const body = Buffer.from(JSON.stringify({ icao: hex, r: "N1", t: "A320", timestamp: T0, trace })), h = Buffer.alloc(512);
    h.write(`./traces/${hex.slice(-2)}/trace_full_${hex}.json`, 0); h.write(body.length.toString(8).padStart(11, "0"), 124); h.write("0", 156); h.write("ustar", 257);
    out.push(h, body, Buffer.alloc(Math.ceil(body.length / 512) * 512 - body.length));
  }
  out.push(Buffer.alloc(1024));
  return Buffer.concat(out);
}
test("a fading day is built whole from both copies, and a picked flight reads both", async () => {
  const one = tarOf(1000, 0, 82_000, 0xa00000), two = tarOf(1001, 0, 86_400, 0xa00000); // the last plane is in the second only
  const at: FetchLike = async (url, init) => {
    const b = /prod-0\.tar\.aa$/.test(url) ? one : /staging-0\.tar$/.test(url) ? two : null;
    if (!b) return new Response(null, { status: 404 });
    const m = /bytes=(\d+)-(\d*)/.exec(init.headers?.range ?? "");
    if (!m) return new Response(null, { status: 200, headers: { "content-length": String(b.length) } });
    return new Response(new Uint8Array(b.subarray(Number(m[1]), m[2] ? Number(m[2]) + 1 : b.length)), { status: 206 });
  };
  const real = globalThis.fetch, dir = fs.mkdtempSync(path.join(os.tmpdir(), "skyn-"));
  globalThis.fetch = at as unknown as typeof fetch;
  try {
    const r = await buildDay("2026-12-18", { workers: 0 });
    assert.ok(r);
    assert.deepEqual([r.summary.filled, r.summary.still_thin, r.summary.unreadable], [["20:50-24:00"], [], 0]);
    fs.writeFileSync(path.join(dir, "2026-12-18.sky"), Buffer.concat(r.file));
  } finally { globalThis.fetch = real; }
  try {
    const past = new PastSky({ store: new SkyStore([localSource(() => dir)]), fetchImpl: at });
    const q = { from: T0 + 80_000, to: T0 + 86_000, max: 5000, owner: true };
    const a = await past.track({ hex: "a00000", ...q }), b = await past.track({ hex: "a003e8", ...q });
    assert.equal(a.points.at(-1)?.[0], T0 + 86_100, "past where the first copy fell silent");
    assert.equal(a.points[0][0], T0, "and whole before it");
    assert.equal(b.points.length, 38, "a plane only the second copy heard, in the thin stretch only");
    const s = await past.sky({ box: { w: -85, s: 25, e: -70, n: 45 }, from: T0 + 85_000, to: T0 + 86_000, zoom: 8, max: 2000, exclude: null, owner: true });
    assert.equal(s.hexes_seen, 1001);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
