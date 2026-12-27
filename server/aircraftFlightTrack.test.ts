// The watched plane's logged section (owner report 2026-12-06, tail a2605b):
// the card route returned the newest 500 archived lines, so a 5.02 h, 886-fix
// flight lost its first 126.5 minutes. These tests pin the replacement.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import {
  FlightTrackStore, aircraftFlightTrack, rangeRead, thinEvenly, FLIGHT_MAX_DEFAULT, HELD_AGE_S, STORE_MAX_HEXES,
} from "./aircraftFlightTrack";
import { splitTrips } from "./aircraftTrips";

const here = path.dirname(fileURLToPath(import.meta.url));
const HEX = "a2605b";
const T_TAKEOFF = Date.UTC(2026, 11, 6, 13, 0, 0) / 1000;
const N = 886;
const DUR = Math.round(5.02 * 3600);
const hourName = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 13).replace("T", "-");

interface Line { t: number; i: string; la: number; lo: number; al?: number; ag?: number; ak?: string; sp?: number; g?: boolean }

/** The production shape: 886 fixes over 5.02 h, from 457 m up to 11,582 m and
 *  down again, receive-stamped with a position age; an earlier flight 10 h before. */
function flight(): Line[] {
  const out: Line[] = [];
  for (let k = 0; k < 20; k++) out.push({ t: T_TAKEOFF - 10 * 3600 + k * 60, i: HEX, la: 40 + k / 100, lo: -74, al: 3000, ak: "b" });
  for (let k = 0; k < N; k++) {
    const frac = k / (N - 1);
    const al = Math.round(457 + (11582 - 457) * Math.min(1, frac * 6, (1 - frac) * 6));
    const sp = k === 300 ? 51 : k % 50 === 7 ? 6 : 1;
    out.push({ t: Math.round(T_TAKEOFF + frac * DUR) + sp, i: HEX, la: 38.57 + frac * 2, lo: -90.16 - frac * 3, al, ag: al - 122, ak: "b", sp });
  }
  return out;
}

/** Write lines into hour files: closed hours gzipped, the newest hour plain (still growing). */
function writeArchive(lines: Line[], other = true): string {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "flighttrack-"));
  const dir = path.join(base, "aircraft");
  fs.mkdirSync(dir);
  const byHour = new Map<string, string[]>();
  for (const l of lines) {
    const h = hourName(l.t);
    (byHour.get(h) ?? byHour.set(h, []).get(h)!).push(JSON.stringify(l));
    // another aircraft in every hour file: the reader must filter by hex
    if (other) byHour.get(h)!.push(JSON.stringify({ t: l.t, i: "abc123", la: 1, lo: 2, al: 900 }));
  }
  const hours = Array.from(byHour.keys()).sort();
  for (const h of hours) {
    const body = byHour.get(h)!.join("\n") + "\n";
    if (h === hours[hours.length - 1]) fs.writeFileSync(path.join(dir, `${h}.jsonl`), body);
    else fs.writeFileSync(path.join(dir, `${h}.jsonl.gz`), zlib.gzipSync(body));
  }
  return base;
}

const NOW = T_TAKEOFF + DUR + 60;

test("REGRESSION: a 5-hour, 886-fix flight returns its FIRST fix (takeoff at 457 m), thinned to the default with both ends kept", async () => {
  const base = writeArchive(flight());
  const store = new FlightTrackStore(() => base, () => NOW * 1000);
  const r = await aircraftFlightTrack(HEX, {}, { store, nowMs: NOW * 1000, baseDir: base });
  assert.equal(r.points_total, N, "the whole flight, not the newest 500 lines");
  assert.equal(r.flight!.fixes, N);
  assert.equal(r.flight!.start_t, T_TAKEOFF, "the takeoff fix, at its own time (receive stamp minus sp)");
  assert.equal(r.points[0].t, T_TAKEOFF);
  assert.equal(r.points[0].al, 457);
  assert.equal(r.points[0].alt_m, 457 - 122);
  assert.equal(r.points[0].alt_kind, "geometric");
  assert.equal(r.thinned, true);
  assert.equal(r.count, FLIGHT_MAX_DEFAULT);
  assert.equal(r.max_points, FLIGHT_MAX_DEFAULT);
  assert.equal(r.points[r.points.length - 1].t, T_TAKEOFF + DUR, "the newest fix is kept");
  assert.ok(r.step_s! >= 30 && r.step_s! <= 31, `step ${r.step_s}`);
  assert.ok(r.points.every((p) => typeof p.t === "number" && "al" in p && "la" in p && "lo" in p), "the card's fields are all still there");
  const all = await aircraftFlightTrack(HEX, { max: "2000" }, { store, nowMs: NOW * 1000, baseDir: base });
  assert.equal(all.thinned, false);
  assert.equal(all.count, N);
  assert.equal(all.step_s, null);
});

test("fix time vs receive time: the 51 s-late line is placed at its fix; ?time=receive gives the archive stamp back; held and real are labelled", async () => {
  const base = writeArchive(flight());
  const store = new FlightTrackStore(() => base, () => NOW * 1000);
  const r = await aircraftFlightTrack(HEX, { max: "2000" }, { store, nowMs: NOW * 1000, baseDir: base });
  const fixT = Math.round(T_TAKEOFF + (300 / (N - 1)) * DUR);
  const p = r.points.find((x) => x.t === fixT)!;
  assert.ok(p, "the fix appears at its own time");
  assert.equal(p.t_src, "receive_minus_age");
  assert.equal(p.pt, "held", `sp 51 >= ${HELD_AGE_S}: the feed was re-serving an old position`);
  assert.equal(r.points.filter((x) => x.pt === "held").length, 1);
  assert.ok(!r.points.some((x) => (x.pt as string) === "estimated"), "never estimated");
  const rx = await aircraftFlightTrack(HEX, { from: String(T_TAKEOFF), to: String(T_TAKEOFF + DUR + 60), time: "receive", max: "2000" }, { store, nowMs: NOW * 1000, baseDir: base });
  assert.ok(rx.points.some((x) => x.t === fixT + 51 && x.t_src === "receive"));
});

test("thinning: evenly over time, endpoints always kept, never more than max, one fix never picked twice across a gap", () => {
  const fixes = Array.from({ length: 1000 }, (_, i) => ({ t: i < 500 ? i * 10 : 20_000 + i * 10 }));
  const th = thinEvenly(fixes, 100);
  assert.equal(th.points[0], fixes[0]);
  assert.equal(th.points[th.points.length - 1], fixes[999]);
  assert.ok(th.points.length <= 100);
  assert.equal(new Set(th.points).size, th.points.length);
  for (let i = 1; i < th.points.length; i++) assert.ok(th.points[i].t > th.points[i - 1].t);
  assert.deepEqual(thinEvenly(fixes.slice(0, 50), 100), { points: fixes.slice(0, 50), thinned: false, step_s: null });
});

test("a poll after one new fix does not rescan the hour files: it reads only the appended bytes of the growing file", async () => {
  const base = writeArchive(flight());
  let now = NOW * 1000;
  const store = new FlightTrackStore(() => base, () => now);
  const first = await store.poll(HEX);
  assert.equal(first.stats.hit, false);
  assert.ok(first.stats.files_opened >= 6, "the first poll reads every hour file in the window");
  const again = await store.poll(HEX);
  assert.deepEqual(again.stats, { hit: true, files_opened: 0, bytes_read: 0 }, "nothing new, nothing read");
  const dir = path.join(base, "aircraft");
  const plain = fs.readdirSync(dir).find((f) => f.endsWith(".jsonl"))!;
  const line = JSON.stringify({ t: T_TAKEOFF + DUR + 21, i: HEX, la: 40.6, lo: -93.2, al: 457, ak: "b", sp: 1 }) + "\n";
  fs.appendFileSync(path.join(dir, plain), line);
  now += 30_000;
  const next = await store.poll(HEX);
  assert.deepEqual(next.stats, { hit: true, files_opened: 1, bytes_read: Buffer.byteLength(line) });
  assert.equal(next.fixes[next.fixes.length - 1].t, T_TAKEOFF + DUR + 20);
  assert.equal(next.fixes.length, first.fixes.length + 1);
  // a half-written line is not consumed until it is complete
  fs.appendFileSync(path.join(dir, plain), '{"t":1,"i":"a2605b"');
  const half = await store.poll(HEX);
  assert.equal(half.stats.bytes_read, 0);
});

test("the flights list and the track route agree: same start, end and fix count for the newest flight", async () => {
  const base = writeArchive(flight());
  const store = new FlightTrackStore(() => base, () => NOW * 1000);
  const r = await aircraftFlightTrack(HEX, {}, { store, nowMs: NOW * 1000, baseDir: base });
  const trips = splitTrips(await rangeRead(HEX, base));
  const last = trips[0]; // newest first
  assert.equal(trips.length, 2);
  assert.deepEqual([last.start_t, last.end_t, last.fixes], [r.flight!.start_t, r.flight!.end_t, r.flight!.fixes]);
  // and asking for that trip by its range returns the same flight
  const named = await aircraftFlightTrack(HEX, { from: String(last.start_t), to: String(last.end_t) }, { store, nowMs: NOW * 1000, baseDir: base });
  assert.equal(named.points_total, N);
  assert.equal(named.points[0].t, last.start_t);
});

test("a flight older than the store window is read by range; the response says which source answered", async () => {
  const base = writeArchive(flight());
  const later = (NOW + 3 * 86400) * 1000;
  const store = new FlightTrackStore(() => base, () => later);
  const r = await aircraftFlightTrack(HEX, { from: String(T_TAKEOFF), to: String(T_TAKEOFF + DUR) }, { store, nowMs: later, baseDir: base });
  assert.equal(r.points_total, N);
  assert.equal(r.window.source, "local hour files (range read)");
  const none = await aircraftFlightTrack(HEX, {}, { store, nowMs: later, baseDir: base });
  assert.equal(none.flight, null);
  assert.match(String(none.note), /no archived flight in the last 48 h/);
});

test("bounded (Law IV): at most 32 hex stores, least recently used evicted; idle stores dropped", async () => {
  const base = writeArchive([{ t: NOW - 100, i: "aaaaaa", la: 1, lo: 1, al: 1 }], false);
  let now = NOW * 1000;
  const store = new FlightTrackStore(() => base, () => now);
  for (let i = 0; i < STORE_MAX_HEXES + 5; i++) { now += 1000; await store.poll(i.toString(16).padStart(6, "0")); }
  assert.equal(store.size(), STORE_MAX_HEXES);
  now += 16 * 60_000;
  await store.poll("bbbbbb");
  assert.equal(store.size(), 1, "every store idle past 15 min is dropped");
});

test("wiring: the card route answers aircraft from this module, the flights list reads the same series, the replay splice asks for receive time", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /if \(kind === "aircraft"\) \{[\s\S]{0,300}aircraftFlightTrack\(hex, req\.query/);
  assert.match(routes, /app\.get\("\/api\/data\/aircraft\/trips\/:hex"[\s\S]{0,900}await rangeRead\(hex, archiveBaseDir\(\)\)/);
  const ctl = fs.readFileSync(path.join(here, "..", "client", "src", "lib", "air", "fleetReplayController.ts"), "utf8");
  assert.match(ctl, /\?from=\$\{from\}&to=\$\{to\}&time=receive&max=2000/);
});
