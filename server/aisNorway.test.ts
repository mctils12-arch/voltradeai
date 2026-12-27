import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { EventEmitter } from "node:events";
import {
  decodeAis, payloadBits, AisSentenceDecoder, fixTimeSec, startNorwayAis,
  KYSTVERKET_AIS_ATTRIBUTION, MAX_PENDING_PARTS, NORWAY_RETRY_MIN_MS, NORWAY_SILENT_MS, PART_TTL_MS,
} from "./aisNorway";
import type { AisStatic } from "./aisNorway";
import type { AisFix } from "./aisFeed";
import type { Socket } from "node:net";

// Kystverket's live stream could not be reached from the build machine, so the
// decoder is held to sentences whose decoded values are published elsewhere.
const POS = "!AIVDM,1,1,,B,177KQJ5000G?tO`K>RA1wUbN0TKH,0*5C";
const S5A = "!AIVDM,2,1,1,A,55?MbV02;H;s<HtKR20EHE:0@T4@Dn2222222216L961O5Gf0NSQEp6ClRp8,0*1C";
const S5B = "!AIVDM,2,2,1,A,88888888880,2*25";
const T0 = Date.UTC(2026, 11, 27, 20, 0, 0);

/** the inverse of the decoder, for message types with no published sample */
function encode(fields: [number, number][]): { payload: string; fill: number } {
  let bits = "";
  for (const [v, len] of fields) bits += (v < 0 ? v + 2 ** len : v).toString(2).padStart(len, "0");
  const fill = (6 - (bits.length % 6)) % 6;
  bits += "0".repeat(fill);
  let payload = "";
  for (let i = 0; i < bits.length; i += 6) {
    const c = parseInt(bits.slice(i, i + 6), 2);
    payload += String.fromCharCode(c < 40 ? c + 48 : c + 56);
  }
  return { payload, fill };
}
const sixbit = (s: string, n: number): [number, number][] =>
  Array.from({ length: n }, (_, i) => { const c = i < s.length ? s.charCodeAt(i) : 64; return [c >= 64 ? c - 64 : c, 6]; });
const sum = (body: string): string => {
  let x = 0; for (const c of body) x ^= c.charCodeAt(0);
  return x.toString(16).toUpperCase().padStart(2, "0");
};
const sentence = (m: { payload: string; fill: number }): string => {
  const b = `BSVDM,1,1,,A,${m.payload},${m.fill}`; return `!${b}*${sum(b)}`;
};
const position = (mmsi: number, lon: number, lat: number, sog = 100, cog = 900, nav = 0) => encode([
  [1, 6], [0, 2], [mmsi, 30], [nav, 4], [0, 8], [sog, 10], [0, 1],
  [Math.round(lon * 600_000), 28], [Math.round(lat * 600_000), 27], [cog, 12], [0, 9], [0, 6], [0, 2], [0, 3], [0, 1], [0, 19],
]);

test("decodes a published class A position", () => {
  const r = new AisSentenceDecoder().push(POS, T0);
  assert.ok(r && r.msg.kind === "position");
  const f = r.msg.fix;
  assert.equal(f.mmsi, "477553000");
  assert.equal(f.navStatus, 5);
  assert.equal(f.sog, 0);
  assert.equal(f.cog, 51);
  assert.ok(Math.abs(f.lon - -122.345832) < 1e-5, String(f.lon));
  assert.ok(Math.abs(f.lat - 47.582833) < 1e-5, String(f.lat));
  assert.equal(r.atSec, null, "no tag block, no station time");
});

test("joins a published two-part static report: name, type, destination", () => {
  const d = new AisSentenceDecoder();
  assert.equal(d.push(S5A, T0), null);
  assert.equal(d.pendingSize, 1);
  const r = d.push(S5B, T0 + 50);
  assert.ok(r && r.msg.kind === "static");
  assert.deepEqual(r.msg.static, { mmsi: "351759000", name: "EVER DIADEM", shiptype: 70, destination: "NEW YORK" });
  assert.equal(d.pendingSize, 0);
});

test("class B position and the two halves of its static report", () => {
  const p = encode([[18, 6], [0, 2], [257123456, 30], [0, 8], [52, 10], [0, 1],
    [Math.round(10.5 * 600_000), 28], [Math.round(63.25 * 600_000), 27], [1234, 12], [0, 9], [0, 6], [0, 29]]);
  const m = decodeAis(p.payload, p.fill);
  assert.deepEqual(m, { kind: "position", fix: { mmsi: "257123456", lat: 63.25, lon: 10.5, sog: 5.2, cog: 123.4, navStatus: null } });
  const a = encode([[24, 6], [0, 2], [257123456, 30], [0, 2], ...sixbit("NORDLYS 2", 20)]);
  assert.deepEqual(decodeAis(a.payload, a.fill), { kind: "static", static: { mmsi: "257123456", name: "NORDLYS 2", shiptype: null, destination: null } });
  const b = encode([[24, 6], [0, 2], [257123456, 30], [1, 2], [30, 8], [0, 42], [0, 42], [0, 30], [0, 6]]);
  assert.deepEqual(decodeAis(b.payload, b.fill), { kind: "static", static: { mmsi: "257123456", name: null, shiptype: 30, destination: null } });
});

test("'not available' is null or dropped, never drawn as a value", () => {
  const na = position(257123456, 181, 91);
  assert.equal(decodeAis(na.payload, na.fill), null, "181/91 means no position");
  const p = position(257123456, -9.5, 71, 1023, 3600, 15);
  const m = decodeAis(p.payload, p.fill);
  assert.ok(m?.kind === "position");
  assert.deepEqual([m.fix.lon, m.fix.lat, m.fix.sog, m.fix.cog, m.fix.navStatus], [-9.5, 71, null, null, null]);
});

test("stations that are not ships are left out", () => {
  for (const id of [2573345, 992576001, 111257001, 970012345]) {
    const p = position(id, 10, 60);
    assert.equal(decodeAis(p.payload, p.fill), null, String(id));
  }
});

test("damaged input is dropped and counted", () => {
  const d = new AisSentenceDecoder();
  assert.equal(d.push(POS.replace("177K", "177L"), T0), null, "checksum");
  assert.equal(d.push("not a sentence", T0), null);
  assert.equal(d.push("", T0), null);
  assert.equal(d.counters.bad, 2);
  assert.equal(payloadBits("1X", 0), null, "X..._ are outside the 6-bit alphabet");
  assert.equal(payloadBits("1", 6), null);
  const short = position(257123456, 10, 60);
  assert.equal(decodeAis(short.payload.slice(0, 12), 0), null, "truncated");
});

test("the station's own time is used when sane, else the time of receipt", () => {
  const sec = T0 / 1000;
  const tag = `s:2573345,c:${sec - 7}`;
  const r = new AisSentenceDecoder().push(`\\${tag}*${sum(tag)}\\${POS}`, T0);
  assert.equal(r?.atSec, sec - 7);
  const bad = new AisSentenceDecoder().push(`\\${tag.replace("s:2", "s:3")}*${sum(tag)}\\${POS}`, T0);
  assert.ok(bad); assert.equal(bad.atSec, null, "a damaged tag gives no time");
  assert.equal(fixTimeSec(sec - 7, T0), sec - 7);
  assert.equal(fixTimeSec(null, T0), sec);
  assert.equal(fixTimeSec(sec + 3600, T0), sec, "a clock an hour ahead");
  assert.equal(fixTimeSec(sec - 86_400, T0), sec, "a clock a day behind");
});

test("unfinished messages are bounded by age and by number", () => {
  const d = new AisSentenceDecoder();
  d.push(S5A, T0);
  assert.equal(d.push(S5B, T0 + PART_TTL_MS + 1), null, "an old first part is not joined to a new second part");
  for (let i = 0; i < MAX_PENDING_PARTS + 50; i++) {
    const tag = `s:${i}`; d.push(`\\${tag}*${sum(tag)}\\${S5A}`, T0);
  }
  assert.ok(d.pendingSize <= MAX_PENDING_PARTS);
});

class FakeSocket extends EventEmitter {
  destroyed = false; onSilent: (() => void) | null = null;
  setEncoding() { return this; }
  setTimeout(ms: number, cb: () => void) { assert.equal(ms, NORWAY_SILENT_MS); this.onSilent = cb; return this; }
  destroy() { this.destroyed = true; return this; }
}

test("the feed delivers fixes across chunk borders, reports its state, and redials after silence", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const socks: FakeSocket[] = [], fixes: AisFix[] = [], statics: AisStatic[] = [], logs: string[] = [];
  let clock = T0;
  const feed = startNorwayAis({
    connect: () => { const s = new FakeSocket(); socks.push(s); return s as unknown as Socket; },
    now: () => clock, log: (m) => logs.push(m), onFix: (f) => fixes.push(f), onStatic: (s) => statics.push(s),
  });
  assert.equal(feed.status().status, "never");
  const one = sentence(position(257123456, 10.5, 63.25)) + "\r\n";
  socks[0].emit("data", one.slice(0, 20));
  assert.equal(fixes.length, 0);
  socks[0].emit("data", one.slice(20) + `${S5A}\r\n${S5B}\r\n`);
  assert.deepEqual(fixes, [{ mmsi: "257123456", lat: 63.25, lon: 10.5, sog: 10, cog: 90, navStatus: 0,
    name: null, shiptype: null, destination: null, at: T0 / 1000 }]);
  assert.equal(statics[0].name, "EVER DIADEM");
  assert.equal(feed.status().status, "ok");
  assert.equal(feed.status().count, 1);

  clock += NORWAY_SILENT_MS * 2 + 1;
  socks[0].onSilent!();
  socks[0].emit("close");
  assert.equal(socks[0].destroyed, true);
  assert.equal(feed.status().status, "error");
  assert.match(feed.status().error!, /silent/);
  assert.equal(socks.length, 1, "waits before dialling again");
  t.mock.timers.tick(NORWAY_RETRY_MIN_MS);
  assert.equal(socks.length, 2, "one redial, though silence and close both fired");
  socks[1].emit("error", new Error("ECONNREFUSED"));
  t.mock.timers.tick(NORWAY_RETRY_MIN_MS);
  assert.equal(socks.length, 2, "the wait grows");
  t.mock.timers.tick(NORWAY_RETRY_MIN_MS);
  assert.equal(socks.length, 3);
  assert.equal(logs.length, 1, "a long outage is one log line");
  socks[2].emit("data", one);
  assert.equal(feed.status().status, "ok");
  assert.equal(feed.status().error, undefined);
  feed.stop();
  socks[2].emit("close");
  t.mock.timers.tick(10 * 60_000);
  assert.equal(socks.length, 3, "stopped for good");
});

test("wired: the server starts the feed, guards and bounds its fixes, and credits it", () => {
  const root = path.join(import.meta.dirname, "..");
  const routes = fs.readFileSync(path.join(root, "server/routes.ts"), "utf8");
  assert.match(routes, /const norwayAis = startNorwayAis\(\{/);
  const body = routes.slice(routes.indexOf("const norwayAis = startNorwayAis("), routes.indexOf("const regionalVesselSources"));
  assert.match(body, /newerVesselFix\(vesselPositions\.get\(f\.mmsi\)\?\.at, f\.at \* 1000\)/);
  assert.match(body, /boundVesselMaps\(\)/);
  assert.match(routes, /key: "kystverket-ais"/);
  const credits = JSON.parse(fs.readFileSync(path.join(root, "datacore/attributions.json"), "utf8"));
  const row = credits.sources.find((s: { id: string }) => s.id === "kystverket-ais");
  assert.equal(row?.credit, KYSTVERKET_AIS_ATTRIBUTION);
  assert.equal(row?.commercial_ok, true);
});
