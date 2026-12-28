// The worldwide snapshot's rows through a restart (livePositionsStore.ts).
import { test } from "node:test";
import assert from "node:assert/strict";
import express from "express";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { AddressInfo } from "node:net";
import { registerGlobalAircraftRoutes } from "./globalAircraft";
import { GlobalSnapshot, SNAPSHOT_EVICT_MS, type SnapRow } from "./globalSnapshot";
import { LIVE_POSITIONS_SNAPSHOT, keepLivePositions, savedPosition } from "./livePositionsStore";
import { saveSnapshot } from "./derivedSnapshot";
import { answerColdViewport, FillProgress, heldRowsForPlan } from "./aircraftViewportFirst";
import { planDiscs } from "./aircraftTiling";
import { LaddRegistry } from "./laddRegistry";

const T0 = Date.parse("2026-12-28T12:46:46Z");
const ENV = {} as NodeJS.ProcessEnv;
const nobody = () => false;
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "live-positions-"));
const listeners = () => process.listenerCount("SIGTERM");

const row = (hex: string, seenAt: number, o: Partial<SnapRow> = {}): SnapRow => ({
  hex, lon: -80.84, lat: 35.23, altFt: 9_000, gsKt: 240, trk: 181.5, callsign: `C${hex}`, type: "A321", cat: "A3",
  gnd: false, reg: `N${hex}`, src: "adsbfi", via: "sweep-failover", seenAt, ...o,
});
/** a process that held `rows` when a release stopped it at T0 */
const stoppedWith = (dir: string, rows: SnapRow[], env = ENV, isPrivate: (h: string, c: string | null) => boolean = nobody) => {
  const s = new GlobalSnapshot();
  const h = keepLivePositions(s, { dir, env, now: () => T0, isPrivate });
  s.restore(rows, T0);
  const saved = h.save();
  h.stop();
  return { saved, status: h.status() };
};
const bootAt = (dir: string, t: number, env = ENV, isPrivate: (h: string, c: string | null) => boolean = nobody) => {
  const s = new GlobalSnapshot();
  const h = keepLivePositions(s, { dir, env, now: () => t, isPrivate });
  h.stop();
  return { s, status: h.status() };
};

test("a release no longer empties the map: every row comes back as it was, at its own fix time", () => {
  const dir = tmp();
  const a = row("a0b1c2", T0 - 5_000);
  const b = row("~2f00aa", T0 - 200_000, { altFt: null, gsKt: null, trk: null, callsign: null, type: null, cat: null, reg: null, gnd: true, src: "flyitalyadsb" });
  assert.equal(stoppedWith(dir, [a, b]).saved, true);
  const boot = T0 + 30_000;
  const { s, status } = bootAt(dir, boot);
  assert.equal(status.restored_at_boot, 2);
  assert.equal(status.restored_from, T0);
  assert.deepEqual(s.get("a0b1c2"), { ...a, ingestAt: boot });
  assert.deepEqual(s.get("~2f00aa"), { ...b, ingestAt: boot });
  assert.equal(s.summary(boot).oldest_row_age_s, 230, "its true age, not the restart's");
  assert.equal(s.rows({ changedSinceMs: boot }).length, 2, "a map that asks only for changes gets them");
  // it leaves at the moment it would have left anyway
  assert.equal(s.evict(T0 - 200_000 + SNAPSHOT_EVICT_MS + 1), 1);
  assert.equal(s.get("~2f00aa"), undefined);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("nothing too old comes back, and a plane heard again wins over its saved copy", () => {
  const dir = tmp();
  stoppedWith(dir, [row("a00001", T0 - 1_000), row("a00002", T0 - SNAPSHOT_EVICT_MS + 5_000)]);
  const { s, status } = bootAt(dir, T0 + 60_000);
  assert.equal(status.restored_at_boot, 1);
  assert.equal(s.get("a00002"), undefined, "10 minutes old by then");
  assert.equal(bootAt(dir, T0 + SNAPSHOT_EVICT_MS + 1).s.size, 0, "a long stop: the map starts empty, as before");
  const live = new GlobalSnapshot();
  live.restore([row("a00001", T0 + 20_000, { lat: 36 })], T0 + 20_000);
  assert.equal(live.restore([row("a00001", T0 - 1_000)], T0 + 21_000), 0);
  assert.equal(live.get("a00001")!.lat, 36);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("privacy and licences: a listed private aircraft is never written; commercial mode writes and reads back no uncleared provider", () => {
  const dir = tmp();
  const rows = [row("a00001", T0 - 1_000), row("a00002", T0 - 1_000), row("a00003", T0 - 1_000, { src: "flyitalyadsb" }), row("a00004", T0 - 1_000, { src: "adsblol" })];
  stoppedWith(dir, rows, ENV, (hex) => hex === "a00002");
  const file = fs.readFileSync(path.join(dir, fs.readdirSync(dir)[0]), "utf8");
  assert.ok(!file.includes("a00002") && !file.includes("Na00002"));
  // listed only since the copy was written: not shown again either
  assert.deepEqual(bootAt(dir, T0 + 1_000, ENV, (_h, cs) => cs === "Ca00001").s.rows({}).map((r) => r.hex).sort(), ["a00003", "a00004"]);
  const commercial = { AIRCRAFT_MODE: "commercial" } as unknown as NodeJS.ProcessEnv;
  assert.deepEqual(bootAt(dir, T0 + 1_000, commercial).s.rows({}).map((r) => r.src).sort(), ["adsblol", "flyitalyadsb"]);
  stoppedWith(dir, rows, commercial);
  assert.deepEqual(bootAt(dir, T0 + 1_000).s.rows({}).map((r) => r.src).sort(), ["adsblol", "flyitalyadsb"]);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("a missing, torn or odd copy is an empty start, never a crash or an invented plane", () => {
  const dir = tmp();
  assert.deepEqual([bootAt(dir, T0).s.size, bootAt(dir, T0).status.restored_at_boot], [0, null]);
  const good = ["a00001", -80, 35, null, null, null, null, null, null, 0, null, "adsbfi", "viewport", T0];
  const change = (i: number, v: unknown) => good.map((x, j) => (j === i ? v : x));
  assert.ok(savedPosition(good));
  for (const bad of [null, {}, [], good.slice(1), change(0, "zz"), change(0, 5), change(1, 200), change(2, "35"), change(2, null), change(11, null), change(12, ""), change(13, null)]) {
    assert.equal(savedPosition(bad), null, JSON.stringify(bad));
  }
  saveSnapshot(LIVE_POSITIONS_SNAPSHOT, { at: T0, data: { rows: [good, change(13, T0 + 3_600_000), "x", change(2, 91)] } }, dir);
  assert.deepEqual(bootAt(dir, T0 + 1_000).s.rows({}).map((r) => r.hex), ["a00001"], "a fix dated an hour ahead is not believed");
  fs.writeFileSync(path.join(dir, fs.readdirSync(dir)[0]), '{"at":17');
  assert.equal(bootAt(dir, T0).s.size, 0);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("it writes only when something changed, on SIGTERM too, leaves no listener behind, and the switch turns it off", () => {
  const dir = tmp();
  const before = listeners();
  const s = new GlobalSnapshot();
  const h = keepLivePositions(s, { dir, env: ENV, now: () => T0, isPrivate: nobody });
  assert.equal(listeners(), before + 1);
  s.restore([row("a00001", T0)], T0);
  assert.equal(h.save(), true);
  assert.equal(h.save(), false, "nothing changed");
  s.restore([row("a00002", T0)], T0);
  (process.listeners("SIGTERM").at(-1) as () => void)(); // what a release does
  assert.equal(h.status().rows_last_saved, 2);
  h.stop();
  assert.equal(listeners(), before);
  const off = { LIVE_POSITIONS_KEEP: "0" } as unknown as NodeJS.ProcessEnv;
  const o = bootAt(dir, T0, off);
  assert.deepEqual([o.s.size, o.status.enabled], [0, false]);
  assert.equal(stoppedWith(dir, [row("a00003", T0)], off).saved, false);
  assert.equal(listeners(), before);
  // an unwritable place is counted, not thrown
  fs.writeFileSync(path.join(dir, "a-file"), "x");
  const bad = keepLivePositions(s, { dir: path.join(dir, "a-file", "sub"), env: ENV, now: () => T0, isPrivate: nobody });
  assert.equal(bad.save(), false);
  assert.equal(bad.status().save_errors, 1);
  bad.stop();
  fs.rmSync(dir, { recursive: true, force: true });
});

test("the 2026-12-28 case: a close-up view opened right after a restart, with every feed making us wait, shows the planes it knew", async () => {
  const dir = tmp();
  stoppedWith(dir, [row("a00001", T0 - 20_000)]);
  const plan = planDiscs(35.1, 35.4, -81, -80.6);
  const refused = () => { const p = Promise.reject(new Error("adsblol held by its daily quota | airplaneslive in backoff | adsbfi in backoff")); p.catch(() => {}); return p; };
  const ask = (s: GlobalSnapshot, t: number) => answerColdViewport({
    full: refused(), held: () => heldRowsForPlan(s.rows({}), plan, t), progress: new FillProgress(plan.centers.length), deadlineMs: 50, sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
  });
  await assert.rejects(ask(new GlobalSnapshot(), T0 + 30_000), /in backoff/, "before: no planes at all");
  const got = await ask(bootAt(dir, T0 + 30_000).s, T0 + 30_000);
  assert.equal(got.kind, "partial");
  assert.deepEqual(got.kind === "partial" && got.aircraft.map((a) => [a.icao24, a.seen_pos, a.stale]), [["a00001", 50, false]]);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("wired: the worldwide endpoint serves the kept rows on its first answer and says so", async () => {
  const dir = tmp();
  const now = Date.now();
  const many = Array.from({ length: 1_200 }, (_, i) => row((0xa10000 + i).toString(16), now - 30_000));
  const s0 = new GlobalSnapshot();
  const h0 = keepLivePositions(s0, { dir, env: ENV, isPrivate: nobody });
  s0.restore([...many, row("abcdef", now - 1_000, { callsign: "PRIV1" })], now);
  h0.save(); h0.stop();
  const ladd = new LaddRegistry();
  ladd.note([{ icao24: "abcdef" }]);
  const boot = (positionsDir?: string | null) => {
    const app = express();
    const h = registerGlobalAircraftRoutes(app, {
      env: { GLOBAL_SWEEP_ENABLED: "0" } as unknown as NodeJS.ProcessEnv, sites: [], baseDir: dir, readFree: () => 0, ladd,
      fetchImpl: (async () => { throw new Error("no network in tests"); }) as unknown as typeof fetch, positionsDir,
    });
    return { app, h };
  };
  const { app, h } = boot(dir);
  const srv = app.listen(0);
  try {
    const d = await (await fetch(`http://127.0.0.1:${(srv.address() as AddressInfo).port}/api/data/aircraft/global`)).json() as {
      count: number; rows: unknown[][]; coverage: { snapshot: { kept: { restored_at_boot: number } } };
    };
    assert.equal(d.count, 1_200);
    assert.equal(d.coverage.snapshot.kept.restored_at_boot, 1_200, "the private one stayed out");
    assert.ok(d.rows.every((r) => r[0] !== "abcdef"));
  } finally {
    srv.close();
    h.stop();
  }
  const none = boot(); // an injected fetch and no folder named: a test never reads or writes the real copy
  assert.equal(none.h.snapshot.size, 0);
  none.h.stop();
  fs.rmSync(dir, { recursive: true, force: true });
});

test("one stop signal, both copies: a real process that also saves its filed plans writes the two files before it exits the way bot.ts does", async () => {
  const dir = tmp();
  const here = path.dirname(fileURLToPath(import.meta.url));
  const from = (f: string) => JSON.stringify(pathToFileURL(path.join(here, f)).href);
  const script = path.join(dir, "server.mts");
  fs.writeFileSync(script, `
    import { GlobalSnapshot } from ${from("globalSnapshot.ts")};
    import { keepLivePositions } from ${from("livePositionsStore.ts")};
    import { SwimPlanStore } from ${from("swimSfdps.ts")};
    import { startPlanHistoryPersistence } from ${from("flightPlans.ts")};
    // bot.ts listens first and exits only after its own network call
    process.on("SIGTERM", async () => { await new Promise((r) => setTimeout(r, 20)); process.exit(0); });
    const dir = ${JSON.stringify(dir)};
    const s = new GlobalSnapshot();
    keepLivePositions(s, { dir, env: {} as NodeJS.ProcessEnv, isPrivate: () => false });
    startPlanHistoryPersistence(new SwimPlanStore(), dir, 3_600_000, () => false);
    s.restore([{ hex: "a00001", lon: -80, lat: 35, altFt: null, gsKt: null, trk: null, callsign: null, type: null, cat: null, gnd: false, reg: null, src: "adsbfi", via: "viewport", seenAt: Date.now() }]);
    setInterval(() => {}, 1_000);
    console.log("READY");
  `);
  const p = spawn(process.execPath, ["--import", "tsx", script], { cwd: path.join(here, ".."), stdio: ["ignore", "pipe", "inherit"] });
  await new Promise<void>((resolve, reject) => {
    p.stdout.on("data", (b: Buffer) => { if (b.toString().includes("READY")) resolve(); });
    p.on("exit", (code) => reject(new Error(`stopped early (${code})`)));
  });
  const files = () => fs.readdirSync(dir).filter((f) => f.endsWith(".json")).sort();
  assert.deepEqual(files(), [], "nothing written yet: the timers have not come round");
  p.removeAllListeners("exit");
  const code = new Promise((resolve) => p.on("exit", resolve));
  p.kill("SIGTERM");
  assert.equal(await code, 0);
  assert.ok(files().includes("voltrade_derived_snapshot_live_positions.json"));
  assert.ok(files().includes("voltrade_derived_snapshot_swim_plans.json"));
  assert.equal(bootAt(dir, Date.now()).s.size, 1);
  fs.rmSync(dir, { recursive: true, force: true });
});
