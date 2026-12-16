// server/vesselTrackSanity.ts — the vessel track reads' sanity shaping and the
// latest-position store guard (2026-12-16, owner report "SHIP TRACKS ZIGZAG").
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import { vesselTrackPayload, sanitizeWindowVesselPoints, newerVesselFix } from "./vesselTrackSanity";
import { readWindow, hourName } from "./aircraftWindow";

const fixture = (m: string) =>
  JSON.parse(fs.readFileSync(path.join(import.meta.dirname, "__fixtures__", "vessel_zigzag", `${m}.json`), "utf8"));

test("vesselTrackPayload: the captured two-transmitter track returns the main line, the other transmitter, and the card note", () => {
  const f = fixture("268268603");
  const p = vesselTrackPayload(f.points, f.shiptype);
  assert.equal(p.sanity.mmsi_collision, true);
  assert.equal(p.sanity.cap_kn, 35);
  assert.equal(p.other_transmitters.length, 1);
  const o = p.other_transmitters[0];
  assert.equal(o.count, o.points.length);
  assert.equal(o.from, o.points[0].t);
  assert.equal(o.to, o.points[o.points.length - 1].t);
  assert.match(p.sanity.note || "", /Two transmitters report this MMSI/);
  for (let k = 1; k < p.points.length; k++) assert.ok(p.points[k].t >= p.points[k - 1].t, "time-ordered");
});

test("vesselTrackPayload: a clean track is returned as is, with no note", () => {
  const f = fixture("636092313");
  const p = vesselTrackPayload(f.points, f.shiptype);
  assert.deepEqual(p.points, f.points);
  assert.deepEqual(p.other_transmitters, []);
  assert.equal(p.sanity.mmsi_collision, false);
  assert.equal(p.sanity.note, undefined);
});

test("vesselTrackPayload: unknown ship type uses the unknown-type cap and still drops a 1,700 kn jump", () => {
  const f = fixture("210017000");
  const p = vesselTrackPayload(f.points, null);
  assert.equal(p.sanity.cap_kn, 80);
  assert.ok(!p.points.some((x: { lo: number }) => x.lo < 15));
});

test("sanitizeWindowVesselPoints keeps the window's tuple rows and counts the other transmitter's", () => {
  const rows: Array<[number, number, number, number | null]> = [];
  for (let k = 0; k < 10; k++) rows.push(k % 2 === 0 ? [1000 + k * 600, 60.0, 25.0 + k * 0.01, null] : [1000 + k * 600, 54.36, 9.85, null]);
  const r = sanitizeWindowVesselPoints(rows, 70);
  assert.equal(r.rows.length, 5);
  assert.equal(r.otherTransmitterRows, 5);
  assert.ok(r.rows.every((x) => rows.includes(x)), "the same row objects, not copies");
});

test("readWindow kind=vessels: an MMSI heard from two transmitters replays one ship, says so, and other MMSIs are untouched", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-vsanity-"));
  const T0 = Math.floor(Date.parse("2026-08-10T12:00:00Z") / 1000);
  const dir = path.join(base, "vessels");
  fs.mkdirSync(dir, { recursive: true });
  const lines: string[] = [];
  for (let k = 0; k < 6; k++) {
    // 210017000: Helsinki ship and a Kiel Canal transmitter alternating (both inside the wide box)
    const a = k % 2 === 0;
    lines.push(JSON.stringify({ t: T0 + 60 + k * 300, i: "210017000", la: a ? 60.2 : 54.36, lo: a ? 25.19 + k * 0.01 : 9.85, st: 70 }));
    lines.push(JSON.stringify({ t: T0 + 90 + k * 300, i: "244010352", la: 55.0 + k * 0.01, lo: 12.0, st: 70 }));
  }
  fs.writeFileSync(path.join(dir, `${hourName(T0)}.jsonl`), lines.join("\n") + "\n");
  const r = await readWindow({ kind: "vessels", bbox: { w: 0, s: 50, e: 30, n: 65 }, fromSec: T0, toSec: T0 + 3600, zoom: 10, baseDir: base });
  const zig = r.hexes.find((h) => h.i === "210017000")!;
  assert.equal(zig.points.length, 3);
  assert.equal(zig.other_transmitter_rows, 3);
  const lats = new Set(zig.points.map((p) => p[1]));
  assert.equal(lats.size, 1, "one transmitter only on the replayed line");
  const clean = r.hexes.find((h) => h.i === "244010352")!;
  assert.equal(clean.points.length, 6);
  assert.equal(clean.other_transmitter_rows, undefined);
  assert.match(r.note || "", /second transmitter on the same MMSI/);
  fs.rmSync(base, { recursive: true, force: true });
});

test("newerVesselFix: an older fix never replaces a newer held one", () => {
  assert.equal(newerVesselFix(undefined, 1000), true);
  assert.equal(newerVesselFix(null, 1000), true);
  assert.equal(newerVesselFix(2000, 1000), false, "the Digitraffic fix ~80 s older than the aisstream one is refused");
  assert.equal(newerVesselFix(1000, 1000), true);
  assert.equal(newerVesselFix(1000, 2000), true);
});
