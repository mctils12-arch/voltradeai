import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { API_TRACK_MAX_POINTS, trackAnswer, trackHours, trackId, trackRequest, trackWindow } from "./apiTrack";
import { recentTrackAsync } from "./datacoreArchive";

const NOW = Date.UTC(2026, 11, 28, 15, 0, 0);
const at = (hoursAgo: number, la = 50, lo = 1) => ({ t: NOW / 1000 - hoursAgo * 3600, la, lo });

test("ids are checked per kind and come back as the archive keeps them", () => {
  assert.deepEqual(trackId("aircraft", "A1B2C3"), { ok: true, id: "a1b2c3" });
  assert.deepEqual(trackId("aircraft", "~2A3b4c"), { ok: true, id: "~2a3b4c" });
  assert.deepEqual(trackId("vessels", "366999001"), { ok: true, id: "366999001" });
  assert.equal(trackId("vessels", "2275300").ok, true, "a leading zero lost by the feed");
  assert.deepEqual(trackId("trains", "FI-62-2026-12-28"), { ok: true, id: "FI-62-2026-12-28" });
  assert.equal(trackId("trains", "NO-VYG-75-62").ok, true);
  for (const [kind, id] of [["aircraft", "a1b2c"], ["aircraft", "~~~~~~"], ["aircraft", "N843SX"], ["vessels", "1"], ["vessels", "3669990012"], ["vessels", "a1b2c3"], ["trains", "62"], ["trains", ""]] as const) {
    assert.equal(trackId(kind, id).ok, false, `${kind} ${id}`);
  }
});

test("the keyed address takes three kinds", () => {
  assert.deepEqual(trackRequest("vessels", "366999001"), { ok: true, kind: "vessels", id: "366999001" });
  assert.deepEqual(trackRequest("buses", "1"), { ok: false, error: "kind must be aircraft, vessels or trains" });
  assert.equal(trackRequest("aircraft", "zz").ok, false);
});

test("hours: 24 when left out, held within 1 to 48", () => {
  assert.deepEqual([undefined, "6", "0", "-3", "168"].map(trackHours), [24, 6, 1, 1, 48]);
});

test("the window never claims more than the read holds", () => {
  const yesterday = Date.UTC(2026, 11, 27) / 1000;
  assert.deepEqual(trackWindow(24, NOW), { from: NOW / 1000 - 86_400, to: NOW / 1000 });
  assert.deepEqual(trackWindow(48, NOW), { from: yesterday, to: NOW / 1000 }, "39 hours can be reached at 3 PM UTC");
});

test("only positions inside the asked hours come back, with the window that was read", () => {
  const read = [at(30), at(10), at(5), at(1)];
  const six = trackAnswer({ id: "a1b2c3", kind: "aircraft", read, hours: 6, nowMs: NOW });
  assert.deepEqual([six.count, six.hours, six.truncated, six.note], [2, 6, false, undefined]);
  const all = trackAnswer({ id: "a1b2c3", kind: "aircraft", read, hours: 48, nowMs: NOW });
  assert.equal(all.count, 4);
  assert.match(all.note ?? "", /less than the hours asked for/);
  assert.match(trackAnswer({ id: "a1b2c3", kind: "aircraft", read: [], hours: 24, nowMs: NOW }).note ?? "", /no recorded positions/);
});

test("a read that hit the limit says older positions may be missing, unless they fall outside the window", () => {
  const read = Array.from({ length: API_TRACK_MAX_POINTS }, (_, i) => at(((API_TRACK_MAX_POINTS - i) * 60) / 3600));
  const day = trackAnswer({ id: "a1b2c3", kind: "aircraft", read, hours: 24, nowMs: NOW });
  assert.equal(day.truncated, true);
  assert.match(day.note ?? "", /newest 500/);
  assert.equal(trackAnswer({ id: "a1b2c3", kind: "aircraft", read, hours: 2, nowMs: NOW }).truncated, false);
});

test("a ship's track is cleaned like the map's: a second transmitter on the number stays apart", () => {
  const here = Array.from({ length: 12 }, (_, i) => at(6 - i * 0.4, 50 + i * 0.01, 1));
  const far = Array.from({ length: 12 }, (_, i) => at(12 - i * 0.4, -30, 100 + i * 0.01));
  const r = trackAnswer({ id: "366999001", kind: "vessels", read: [...here, ...far].sort((a, b) => a.t - b.t), hours: 24, nowMs: NOW, shiptype: 70 });
  assert.equal(r.count, 12);
  assert.ok(r.points.every((p) => p.la > 0));
  assert.equal(r.other_transmitters?.[0].count, 12);
  assert.equal(r.sanity?.mmsi_collision, true);
  assert.equal(trackAnswer({ id: "FI-1", kind: "trains", read: here, hours: 24, nowMs: NOW }).sanity, undefined);
});

test("API_TRACK_MAX_POINTS is the archive read's own limit", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-track-"));
  fs.mkdirSync(path.join(base, "aircraft"));
  fs.writeFileSync(path.join(base, "aircraft", "2026-12-28-14.jsonl"),
    Array.from({ length: 620 }, (_, i) => JSON.stringify({ t: NOW / 1000 - 3600 + i, i: "a1b2c3", la: 50, lo: 1 })).join("\n"));
  assert.equal((await recentTrackAsync("aircraft", "a1b2c3", base, NOW)).length, API_TRACK_MAX_POINTS);
  fs.rmSync(base, { recursive: true, force: true });
});

test("both track routes check the id before they read", () => {
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  for (const p of ["/api/data/track/:kind/:id", "/api/v1/tracks/:kind/:id"]) {
    const handler = routes.split(`app.get("${p}"`)[1].split("\n  });")[0];
    const check = Math.max(handler.indexOf("trackId(kind, req.params.id)"), handler.indexOf("trackRequest(req.params.kind, req.params.id)"));
    assert.ok(check > 0 && check < handler.indexOf("await "), p);
  }
});
