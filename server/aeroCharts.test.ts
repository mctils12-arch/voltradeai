// aeroCharts.test.ts — FAA chart tile read-through cache: URL/key building,
// edition keying, the 56-day cycle, and every cache path (tmp hit/miss,
// R2 hit/miss, upstream 404 -> empty, upstream error -> 502 not cached).

import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";

import {
  AERO_CHARTS, AERO_EMPTY_PNG, AERO_TMP_ENTRY_FLOOR_BYTES, aeroCacheControl, aeroCacheKey, aeroClientTileTemplate,
  aeroUpstreamTileUrl, addDays, createAeroChartService, createTmpLru, editionInfo, faaCycleStart,
  isAeroChartId, parseEditionFromSubject, prefetchTiles, sniffImageType, validTile, handleAeroTile, overviewTiles,
  aeroCycleHealth, aeroChartHealth,
} from "./aeroCharts";
import type { R2Client } from "./r2Client";
import sharp from "sharp";
import { AERO_OVERVIEW_MIN_ZOOM, aeroServedMinZoom } from "./aeroCharts";

const JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4]);
const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 9, 9]);
const NOW = Date.parse("2026-09-30T12:00:00Z");

function tmpDir(): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), "aero-test-"));
}

interface FakeFetchLog { urls: string[] }
function fakeFetch(route: (url: string) => { status: number; body?: Buffer | string; json?: unknown }, log: FakeFetchLog) {
  return (async (input: string | URL | Request) => {
    const url = String(input);
    log.urls.push(url);
    const r = route(url);
    const body = r.json !== undefined ? JSON.stringify(r.json) : r.body ?? "";
    return new Response(typeof body === "string" ? body : new Uint8Array(body), { status: r.status });
  }) as typeof fetch;
}

const META = (subject: string, minLOD = 8, maxLOD = 12) => ({ status: 200, json: { minLOD, maxLOD, documentInfo: { subject } } });

function fakeR2(): R2Client & { store: Map<string, Buffer>; gets: number; puts: number } {
  const store = new Map<string, Buffer>();
  const r: R2Client & { store: Map<string, Buffer>; gets: number; puts: number } = {
    configured: true, store, gets: 0, puts: 0,
    async putObject(key, body) { r.puts++; store.set(key, Buffer.from(body)); return { ok: true }; },
    async getObject(key) {
      r.gets++;
      const b = store.get(key);
      return b ? { ok: true, status: 200, body: b } : { ok: false, status: 404 };
    },
    async getObjectToFile() { return { ok: false }; },
    async headObject(key) { return { ok: true, exists: store.has(key) }; },
    async listObjects() { return { ok: true, objects: [], prefixes: [], truncated: false, pages: 0 }; },
    async deleteObjects() { return { ok: true, requested: 0, errors: [] }; },
    async deleteObject() { return { ok: true }; },
  };
  return r;
}

const flush = () => new Promise<void>((r) => setImmediate(r));

// ── pure ─────────────────────────────────────────────────────────────────────

test("upstream URL uses ArcGIS {z}/{y}/{x} order; cache key is edition-scoped; client template pins the edition", () => {
  assert.equal(aeroUpstreamTileUrl("sectional", 9, 117, 210),
    "https://tiles.arcgis.com/tiles/ssFJjBXIUyZDrSYZ/arcgis/rest/services/VFR_Sectional/MapServer/tile/9/210/117");
  assert.equal(aeroUpstreamTileUrl("ifrlow", 8, 1, 2).includes("/IFR_AreaLow/"), true);
  assert.equal(aeroCacheKey("tac", "2026-07-09", 10, 234, 421), "aero/tac/2026-07-09/10/421/234");
  assert.notEqual(aeroCacheKey("tac", "2026-07-09", 10, 1, 1), aeroCacheKey("tac", "2026-09-03", 10, 1, 1));
  assert.equal(aeroClientTileTemplate("ifrhigh", "2026-05-14"), "/tiles/aero/ifrhigh/{z}/{x}/{y}?e=2026-05-14");
  assert.equal(aeroClientTileTemplate("ifrhigh", null), "/tiles/aero/ifrhigh/{z}/{x}/{y}");
  assert.ok(isAeroChartId("sectional") && !isAeroChartId("../etc"));
  assert.match(AERO_CHARTS.ifrlow.label, /Enroute \+ Area/, "IFR_AreaLow is named for what it actually carries");
});

test("tile coordinate validation", () => {
  assert.ok(validTile(0, 0, 0));
  assert.ok(validTile(9, 511, 511));
  assert.ok(!validTile(9, 512, 0));
  assert.ok(!validTile(3, -1, 0));
  assert.ok(!validTile(2.5, 0, 0));
  assert.ok(!validTile(23, 0, 0));
});

test("image sniffing: JPEG, PNG, and junk (an HTML error page is never cached as a tile)", () => {
  assert.equal(sniffImageType(JPEG), "image/jpeg");
  assert.equal(sniffImageType(PNG), "image/png");
  assert.equal(sniffImageType(AERO_EMPTY_PNG), "image/png");
  assert.equal(sniffImageType(Buffer.from("<html>")), null);
});

test("edition parsing from the service's documentInfo.subject", () => {
  assert.equal(parseEditionFromSubject("Updated with the latest charts on 07-09-2026."), "2026-07-09");
  assert.equal(parseEditionFromSubject("Updated with the latest charts on 05-14-2026"), "2026-05-14");
  assert.equal(parseEditionFromSubject("updated 5/14/2026"), "2026-05-14");
  // the IFR High service writes a two-digit year (read live 2026-12-27)
  assert.equal(parseEditionFromSubject("Updated with the latest charts on 10-29-26."), "2026-10-29");
  assert.equal(parseEditionFromSubject("Updated 02-31-26"), null);
  assert.equal(parseEditionFromSubject("part 110-29-261"), null, "digits inside a longer number are not a date");
  assert.equal(parseEditionFromSubject("Updated 02-31-2026"), null);
  assert.equal(parseEditionFromSubject(""), null);
  assert.equal(parseEditionFromSubject(null), null);
});

test("FAA 56-day cycle: known editions land on cycle boundaries; expiry and 'behind current cycle' are honest", () => {
  // the service's own reported editions are cycle starts
  assert.equal(faaCycleStart(Date.parse("2026-05-14T00:00:00Z")), "2026-05-14");
  assert.equal(faaCycleStart(Date.parse("2026-07-09T08:00:00Z")), "2026-07-09");
  assert.equal(faaCycleStart(Date.parse("2026-07-08T23:59:00Z")), "2026-05-14");
  assert.equal(faaCycleStart(NOW), "2026-09-03");
  assert.equal(addDays("2026-07-09", 56), "2026-09-03");
  const e = editionInfo("2026-07-09", NOW);
  assert.deepEqual({ ...e }, {
    edition: "2026-07-09", source: "service-metadata", effective: "2026-07-09", expires: "2026-09-03",
    expired: true, currentFaaCycle: "2026-09-03", behindCurrentCycle: true,
  });
  const cur = editionInfo("2026-09-03", NOW);
  assert.equal(cur.expired, false);
  assert.equal(cur.behindCurrentCycle, false);
  const unk = editionInfo(null, NOW);
  assert.equal(unk.source, "unverified");
  assert.equal(unk.effective, null, "no effective date is claimed without service metadata");
  assert.match(unk.edition, /^unverified-2026-09-03$/);
});

test("cache-control: immutable only when the request pins the current edition", () => {
  assert.match(aeroCacheControl("2026-07-09", "2026-07-09"), /immutable/);
  assert.doesNotMatch(aeroCacheControl("2026-05-14", "2026-07-09"), /immutable/);
  assert.doesNotMatch(aeroCacheControl(undefined, "2026-07-09"), /immutable/);
});

test("prefetch enumeration: CONUS, coarse levels first, capped at z9, empty when minzoom > 9", () => {
  const t = prefetchTiles({ minzoom: 8, maxzoom: 12 });
  assert.equal(t[0].z, 8);
  assert.equal(Math.max(...t.map((q) => q.z)), 9);
  for (let i = 1; i < t.length; i++) assert.ok(t[i].z >= t[i - 1].z);
  // Kansas (-98, 38.5) z8 = 58/98 must be inside the box
  assert.ok(t.some((q) => q.z === 8 && q.x === 58 && q.y === 98));
  assert.equal(prefetchTiles({ minzoom: 10, maxzoom: 12 }).length, 0, "TAC starts at z10 — nothing to pre-bake");
  // bounded: whole CONUS sectional z8-9 is a few thousand tiles, not millions
  assert.ok(t.length > 1000 && t.length < 8000, String(t.length));
});

test("tmp LRU: byte cap evicts least-recently-used; empty markers still count", () => {
  const dir = tmpDir();
  const lru = createTmpLru(dir, 3 * AERO_TMP_ENTRY_FLOOR_BYTES);
  lru.put("a", Buffer.alloc(0));
  lru.put("b", Buffer.alloc(10));
  lru.put("c", Buffer.alloc(10));
  assert.ok(lru.get("a"), "touch a -> most recent");
  lru.put("d", Buffer.alloc(10));
  assert.equal(lru.get("b"), null, "b was least recently used");
  assert.ok(lru.get("a") && lru.get("c") && lru.get("d"));
  assert.equal(lru.stats().entries, 3);
  assert.equal(lru.stats().evictions, 1);
  assert.ok(lru.stats().bytes <= lru.stats().maxBytes);
});

// ── service: cache paths with a fake fetch ────────────────────────────────────

test("no-R2 path: miss -> upstream -> tmp; second request is a tmp hit with zero upstream calls", async () => {
  const log: FakeFetchLog = { urls: [] };
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(),
    r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("Updated with the latest charts on 07-09-2026.") : { status: 200, body: JPEG }), log),
  });
  const a = await svc.getTile("sectional", 9, 117, 210);
  assert.equal(a.outcome.kind, "tile");
  assert.equal(a.outcome.kind === "tile" && a.outcome.from, "upstream");
  assert.equal(a.edition.edition, "2026-07-09");
  const tileCalls = () => log.urls.filter((u) => u.includes("/tile/")).length;
  assert.equal(tileCalls(), 1);
  const b = await svc.getTile("sectional", 9, 117, 210);
  assert.equal(b.outcome.kind === "tile" && b.outcome.from, "tmp");
  assert.equal(tileCalls(), 1, "cache hit never touches upstream");
  const st = await svc.status();
  assert.equal(st.cache.mode, "tmp-lru");
  assert.equal(st.cache.tmpHits, 1);
  assert.equal(st.charts.find((c) => c.id === "sectional")!.misses, 1);
  assert.equal(st.r2Config.configured, false);
  assert.equal(st.notForNavigation, true);
});

test("upstream 404 = empty (transparent), cached as a 0-byte marker; upstream 500 = error, NOT cached", async () => {
  const log: FakeFetchLog = { urls: [] };
  let tileStatus = 404;
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026") : { status: tileStatus, body: "<html>not found</html>" }), log),
  });
  const a = await svc.getTile("sectional", 9, 1, 1);
  assert.deepEqual(a.outcome, { kind: "empty", from: "upstream" });
  const b = await svc.getTile("sectional", 9, 1, 1);
  assert.deepEqual(b.outcome, { kind: "empty", from: "tmp" }, "the 404 is remembered for the edition");
  tileStatus = 500;
  const c = await svc.getTile("sectional", 9, 2, 2);
  assert.equal(c.outcome.kind, "error");
  const before = log.urls.length;
  const d = await svc.getTile("sectional", 9, 2, 2);
  assert.equal(d.outcome.kind, "error");
  assert.equal(log.urls.length, before + 1, "an error is retried upstream next time, never cached");
  const st = await svc.status();
  assert.equal(st.cache.upstream404, 1);
  assert.equal(st.cache.upstreamErrors, 2);
});

test("an HTML 200 from upstream is an error, never cached as a tile", async () => {
  const log: FakeFetchLog = { urls: [] };
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026") : { status: 200, body: "<html>" }), log),
  });
  assert.equal((await svc.getTile("sectional", 9, 3, 3)).outcome.kind, "error");
});

test("out-of-LOD requests are empty without an upstream call (LOD band read from metadata)", async () => {
  const log: FakeFetchLog = { urls: [] };
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 05-14-2026", 5, 9) : { status: 200, body: JPEG }), log),
  });
  const r = await svc.getTile("ifrhigh", 11, 400, 800);
  assert.deepEqual(r.outcome, { kind: "empty", from: "out-of-range" });
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 0);
});

test("R2 path: miss -> upstream -> PUT under the edition key; next request is an R2 hit", async () => {
  const log: FakeFetchLog = { urls: [] };
  const r2 = fakeR2();
  const svc = createAeroChartService({
    now: () => NOW, env: {}, r2, tmpDir: tmpDir(),
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026") : { status: 200, body: PNG }), log),
  });
  const a = await svc.getTile("tac", 10, 234, 421);
  assert.equal(a.outcome.kind === "tile" && a.outcome.contentType, "image/png");
  await flush();
  assert.ok(r2.store.has("aero/tac/2026-07-09/10/421/234"));
  const b = await svc.getTile("tac", 10, 234, 421);
  assert.equal(b.outcome.kind === "tile" && b.outcome.from, "r2");
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 1);
  assert.equal((await svc.status()).cache.mode, "r2");
});

test("R2 write budget: past the daily cap tiles still serve (tmp overflow); deep 'no tile' markers never PUT", async () => {
  const log: FakeFetchLog = { urls: [] };
  const r2 = fakeR2();
  let t = NOW;
  const svc = createAeroChartService({
    now: () => t, env: { AERO_R2_MAX_PUTS_PER_DAY: "2" }, r2, tmpDir: tmpDir(),
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026")
      : u.includes("/tile/12/") ? { status: 404 } : { status: 200, body: JPEG }), log),
  });
  await svc.getTile("sectional", 9, 1, 1);
  await svc.getTile("sectional", 9, 2, 2);
  await svc.getTile("sectional", 9, 3, 3); // over budget -> tmp
  await flush();
  assert.equal(r2.puts, 2);
  const again = await svc.getTile("sectional", 9, 3, 3);
  assert.equal(again.outcome.kind === "tile" && again.outcome.from, "tmp", "overflow tile served from tmp, not refetched");
  // a z12 404 marker is kept locally only, even with budget left tomorrow
  t = NOW + 24 * 3600_000;
  await svc.getTile("sectional", 12, 5, 5);
  await flush();
  assert.equal(r2.puts, 2);
  assert.deepEqual((await svc.getTile("sectional", 12, 5, 5)).outcome, { kind: "empty", from: "tmp" });
  const st = await svc.status();
  assert.equal(st.cache.r2PutBudgetPerDay, 2);
  assert.equal(st.cache.r2PutsToday, 0, "the day rolled over");
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 4, "every tile fetched upstream exactly once");
});

test("prefetch pauses instead of fetching tiles it could not persist", async () => {
  const log: FakeFetchLog = { urls: [] };
  const r2 = fakeR2();
  const svc = createAeroChartService({
    now: () => NOW, env: { AERO_R2_MAX_PUTS_PER_DAY: "3" }, r2, tmpDir: tmpDir(), sleep: async () => {},
    fetchImpl: fakeFetch((u) => (u.includes("?f=json")
      ? (u.includes("IFR_High") ? META("on 05-14-2026", 5, 5) : META("on 07-09-2026", 13, 14))
      : { status: 200, body: JPEG }), log),
  });
  await svc.runPrefetch();
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 3);
  assert.match((await svc.status()).prefetch.note, /daily R2 write budget \(3\) reached/);
  assert.ok(!r2.store.has("aero/ifrhigh/2026-05-14/_prefetch_done"), "an unfinished bake is never marked done");
});

test("edition keying: a new service edition reads a fresh key space (old tiles never served for the new cycle)", async () => {
  const log: FakeFetchLog = { urls: [] };
  const r2 = fakeR2();
  let t = NOW;
  let subject = "on 07-09-2026";
  const svc = createAeroChartService({
    now: () => t, env: {}, r2, tmpDir: tmpDir(),
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META(subject) : { status: 200, body: JPEG }), log),
  });
  await svc.getTile("sectional", 8, 58, 98);
  await flush();
  subject = "on 09-03-2026";
  t = NOW + 7 * 3600_000; // metadata TTL elapsed
  await svc.getTile("sectional", 8, 58, 98); // triggers the background refresh
  await flush(); await flush();
  const r = await svc.getTile("sectional", 8, 58, 98);
  assert.equal(r.edition.edition, "2026-09-03");
  await flush();
  assert.ok(r2.store.has("aero/sectional/2026-07-09/8/98/58"));
  assert.ok(r2.store.has("aero/sectional/2026-09-03/8/98/58"));
});

test("concurrent requests for one tile share ONE upstream fetch", async () => {
  const log: FakeFetchLog = { urls: [] };
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026") : { status: 200, body: JPEG }), log),
  });
  await svc.edition("sectional");
  await Promise.all([1, 2, 3, 4].map(() => svc.getTile("sectional", 9, 5, 5)));
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 1);
});

test("metadata unreachable: edition is 'unverified', never a claimed effective date; retried after minutes", async () => {
  const log: FakeFetchLog = { urls: [] };
  let t = NOW;
  let up = false;
  const svc = createAeroChartService({
    now: () => t, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? (up ? META("on 07-09-2026") : { status: 503 }) : { status: 200, body: JPEG }), log),
  });
  const e = await svc.edition("ifrlow");
  assert.equal(e.source, "unverified");
  assert.equal(e.effective, null);
  up = true;
  t += 6 * 60_000;
  await svc.edition("ifrlow");
  await flush(); await flush();
  assert.equal((await svc.edition("ifrlow")).edition, "2026-07-09");
});

test("prefetch: R2 only; bakes CONUS tiles + the zoomed-out overview levels for the edition, writes done-markers, skips on the next run", async () => {
  const log: FakeFetchLog = { urls: [] };
  const r2 = fakeR2();
  const svc = createAeroChartService({
    now: () => NOW, env: {}, r2, tmpDir: tmpDir(), sleep: async () => {},
    fetchImpl: fakeFetch((u) => (u.includes("?f=json")
      ? (u.includes("IFR_High") ? META("on 05-14-2026", 5, 5) : META("on 07-09-2026", 13, 14))
      : { status: 200, body: JPEG }), log),
  });
  await svc.runPrefetch();
  await flush();
  // every z5 tile fetched exactly once: the FAA band bake (CONUS) plus every
  // z5 tile beneath an overview tile (z4..z2 over CONUS/AK/HI/PR)
  const need = new Set(prefetchTiles({ minzoom: 5, maxzoom: 5 }).map((t) => `${t.x}/${t.y}`));
  for (const t of overviewTiles(5)) {
    const s = 2 ** (5 - t.z);
    for (let dy = 0; dy < s; dy++) for (let dx = 0; dx < s; dx++) need.add(`${t.x * s + dx}/${t.y * s + dy}`);
  }
  const expected = need.size;
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, expected);
  assert.ok(r2.store.has("aero/ifrhigh/2026-05-14/_prefetch_done"));
  assert.ok(r2.store.has("aero/ifrhigh/2026-05-14/_overview_done"), "the overview stage completed and was marked");
  const ov = overviewTiles(5).find((t) => t.z === 2)!;
  assert.ok(r2.store.has(`aero/ifrhigh/2026-05-14/2/${ov.y}/${ov.x}`), "a whole-country (z2) overview tile was baked");
  const before = log.urls.filter((u) => u.includes("/tile/")).length;
  await svc.runPrefetch();
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, before, "done-marker short-circuits");

  const noR2 = createAeroChartService({ now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch(() => ({ status: 200, body: JPEG }), { urls: [] }) });
  await noR2.runPrefetch();
  assert.match((await noR2.status()).prefetch.note, /R2 not configured/);
});

test("HTTP handler: empty -> 200 transparent PNG; error -> 502 no-store; tile -> bytes + edition header", async () => {
  let tileStatus = 200;
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026") : { status: tileStatus, body: JPEG }), { urls: [] }),
  });
  function call(params: Record<string, string>, query: Record<string, string> = {}) {
    const res = {
      code: 0, headers: {} as Record<string, string>, body: undefined as unknown, headersSent: false,
      setHeader(k: string, v: string) { this.headers[k.toLowerCase()] = v; },
      status(c: number) { this.code = c; return this; },
      json(b: unknown) { this.body = b; return this; },
      end(b?: unknown) { this.body = b; return this; },
    };
    const req = { params, query };
    return handleAeroTile(svc, req as never, res as never).then(() => res);
  }
  const ok = await call({ chart: "sectional", z: "9", x: "10", y: "10" }, { e: "2026-07-09" });
  assert.equal(ok.code, 200);
  assert.equal(ok.headers["content-type"], "image/jpeg");
  assert.equal(ok.headers["x-aero-edition"], "2026-07-09");
  assert.match(ok.headers["cache-control"], /immutable/);
  const oor = await call({ chart: "sectional", z: "3", x: "1", y: "1" });
  assert.equal(oor.code, 200);
  assert.equal(oor.headers["content-type"], "image/png");
  assert.deepEqual(oor.body, AERO_EMPTY_PNG);
  tileStatus = 503;
  const bad = await call({ chart: "sectional", z: "9", x: "11", y: "11" });
  assert.equal(bad.code, 502);
  assert.equal(bad.headers["cache-control"], "no-store");
  assert.equal((await call({ chart: "nope", z: "9", x: "1", y: "1" })).code, 404);
  assert.equal((await call({ chart: "sectional", z: "9", x: "9999", y: "1" })).code, 400);
});

// ── one map at every zoom: overview levels, parent fill (2026-10-05) ────────


async function realJpeg(r: number, g: number, b: number): Promise<Buffer> {
  return sharp({ create: { width: 256, height: 256, channels: 3, background: { r, g, b } } }).jpeg().toBuffer();
}

test("zoomed out below the FAA band: an overview tile is built from the 4 FAA tiles beneath, then cached", async () => {
  const log: FakeFetchLog = { urls: [] };
  const tile = await realJpeg(120, 160, 120);
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026", 8, 12) : { status: 200, body: tile }), log),
  });
  const a = await svc.getTile("sectional", 7, 29, 52);
  assert.equal(a.outcome.kind, "tile");
  assert.equal(a.outcome.kind === "tile" && a.outcome.from, "overview");
  assert.equal(a.outcome.kind === "tile" && a.outcome.contentType, "image/jpeg");
  const fetched = log.urls.filter((u) => u.includes("/tile/"));
  assert.deepEqual(fetched.map((u) => u.split("/tile/")[1]).sort(), ["8/104/58", "8/104/59", "8/105/58", "8/105/59"]);
  const b = await svc.getTile("sectional", 7, 29, 52);
  assert.equal(b.outcome.kind === "tile" && b.outcome.from, "tmp");
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 4, "the overview is cached; no new upstream reads");
});

test("on-demand overview depth is capped: 2 levels build from upstream, deeper answers 'pending' until baked", async () => {
  const log: FakeFetchLog = { urls: [] };
  const tile = await realJpeg(90, 90, 200);
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026", 8, 12) : { status: 200, body: tile }), log),
  });
  const z6 = await svc.getTile("sectional", 6, 14, 26);
  assert.equal(z6.outcome.kind === "tile" && z6.outcome.from, "overview");
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 16, "z6 = 4 z7 overviews = 16 FAA z8 tiles");
  const z5other = await svc.getTile("sectional", 5, 2, 2); // nothing beneath is cached
  assert.deepEqual(z5other.outcome, { kind: "empty", from: "pending" });
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 16, "a too-deep request never fans out upstream");
  // once its four z6 children exist (one built above, three now), z5 builds from cache
  for (const [x, y] of [[15, 26], [14, 27], [15, 27]]) await svc.getTile("sectional", 6, x, y);
  const z5 = await svc.getTile("sectional", 5, 7, 13);
  assert.equal(z5.outcome.kind === "tile" && z5.outcome.from, "overview");
});

test("pending overview tiles are served transparent with no-store (never cached by the browser)", async () => {
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026", 8, 12) : { status: 200, body: JPEG }), { urls: [] }),
  });
  const headers: Record<string, string> = {};
  let status = 0; let sent: Buffer | null = null;
  const res = {
    headersSent: false,
    setHeader(k: string, v: string) { headers[k.toLowerCase()] = v; },
    status(c: number) { status = c; return res; },
    end(b: Buffer) { sent = b; },
    json() { return res; },
  };
  await handleAeroTile(svc, { params: { chart: "sectional", z: "3", x: "1", y: "2" }, query: {} } as never, res as never);
  assert.equal(status, 200);
  assert.equal(headers["x-aero-cache"], "pending");
  assert.equal(headers["cache-control"], "no-store");
  assert.deepEqual(sent, AERO_EMPTY_PNG);
});

test("TAC has no overview (it exists only around ~30 airports): below z10 is out of range, no upstream", async () => {
  const log: FakeFetchLog = { urls: [] };
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026", 10, 12) : { status: 200, body: JPEG }), log),
  });
  assert.deepEqual((await svc.getTile("tac", 9, 117, 210)).outcome, { kind: "empty", from: "out-of-range" });
  assert.deepEqual((await svc.getTile("sectional", 1, 0, 0)).outcome, { kind: "empty", from: "out-of-range" }, `nothing below z${AERO_OVERVIEW_MIN_ZOOM}`);
  assert.equal(log.urls.filter((u) => u.includes("/tile/")).length, 0);
  assert.equal(aeroServedMinZoom("tac", 10), 10);
  assert.equal(aeroServedMinZoom("sectional", 8), AERO_OVERVIEW_MIN_ZOOM);
});

test("IFR Low hole at z12 (outside Area charts) is filled from z11 enlarged; a sectional hole stays a hole", async () => {
  const log: FakeFetchLog = { urls: [] };
  const z11 = await realJpeg(30, 60, 90);
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026", 7, 12)
      : u.includes("/tile/12/") ? { status: 404 } : { status: 200, body: z11 }), log),
  });
  const r = await svc.getTile("ifrlow", 12, 940, 1640);
  assert.equal(r.outcome.kind === "tile" && r.outcome.from, "fill");
  assert.ok(log.urls.some((u) => u.includes("/tile/11/820/470")), "the parent z11 tile was read");
  const again = await svc.getTile("ifrlow", 12, 940, 1640);
  assert.equal(again.outcome.kind === "tile" && again.outcome.from, "tmp", "the fill is cached in place of the hole");
  assert.deepEqual((await svc.getTile("sectional", 12, 940, 1640)).outcome, { kind: "empty", from: "upstream" });
  assert.equal((await svc.status()).cache.fills, 1);
});

test("status and registry keep minzoom = the FAA band and add servedMinzoom = what the client should request", async () => {
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026", u.includes("VFR_Terminal") ? 10 : 8, 12) : { status: 404 }), { urls: [] }),
  });
  const rows = (await svc.status()).charts;
  const sec = rows.find((c) => c.id === "sectional")!;
  assert.deepEqual([sec.servedMinzoom, sec.minzoom, sec.maxzoom, sec.overview], [2, 8, 12, true]);
  const tac = rows.find((c) => c.id === "tac")!;
  assert.deepEqual([tac.servedMinzoom, tac.minzoom, tac.overview], [10, 10, false]);
  const reg = svc.registryEntries().find((c) => c.id === "sectional")!;
  assert.deepEqual([reg.servedMinzoom, reg.minzoom], [2, 8]);
  const low = rows.find((c) => c.id === "ifrlow")!;
  assert.deepEqual([low.servedMinzoom, low.minzoom], [2, 8], "IFR Low's FAA-drawn content starts at z8, not the service's blank z7");
});

test("IFR Low z12 served by the FAA as a TRANSPARENT PNG (its real 'nothing here') is filled from z11; an opaque z12 is left untouched", async () => {
  const log: FakeFetchLog = { urls: [] };
  const z11 = await realJpeg(30, 60, 90);
  const clear = await sharp({ create: { width: 256, height: 256, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0 } } }).png().toBuffer();
  const opaque = await realJpeg(200, 200, 200);
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026", 7, 12)
      : u.includes("/tile/12/1571/926") ? { status: 200, body: clear }
      : u.includes("/tile/12/") ? { status: 200, body: opaque } : { status: 200, body: z11 }), log),
  });
  const hole = await svc.getTile("ifrlow", 12, 926, 1571);
  assert.equal(hole.outcome.kind === "tile" && hole.outcome.from, "fill");
  const px = await sharp(hole.outcome.kind === "tile" ? hole.outcome.body : Buffer.alloc(0)).ensureAlpha().raw().toBuffer();
  assert.equal(px[3], 255, "the hole now shows the enroute chart from z11");
  const area = await svc.getTile("ifrlow", 12, 940, 1640);
  assert.equal(area.outcome.kind === "tile" && area.outcome.from, "upstream", "an Area-chart tile is served as the FAA drew it");
  const before = log.urls.length;
  const again = await svc.getTile("ifrlow", 12, 940, 1640);
  assert.equal(again.outcome.kind === "tile" && again.outcome.from, "tmp");
  assert.equal(log.urls.length, before, "the 'already complete' decision is cached — no second parent read");
});

test("IFR Low: the service claims z7 but z7 is blank over CONUS — z7 and below are built from the z8 chart, never read from FAA z7", async () => {
  const log: FakeFetchLog = { urls: [] };
  const z8 = await realJpeg(40, 80, 120);
  const svc = createAeroChartService({
    now: () => NOW, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("on 07-09-2026", 7, 12) : { status: 200, body: z8 }), log),
  });
  const r = await svc.getTile("ifrlow", 7, 28, 49);
  assert.equal(r.outcome.kind === "tile" && r.outcome.from, "overview");
  const tiles = log.urls.filter((u) => u.includes("/tile/")).map((u) => u.split("/tile/")[1]);
  assert.ok(tiles.every((t) => t.startsWith("8/")), `only z8 FAA tiles read, got ${tiles.join(",")}`);
  assert.equal(tiles.length, 4);
});

// ── the chart cycle must fail loudly when it stops advancing (Law V) ─────────
// 2026-12-05: Sectional, TAC, IFR Low and IFR High served the 2026-09-03
// edition 37 days past its 2026-10-29 expiry. The FAA tile service never loaded
// the 10-29 cycle and our own bake had published nothing; only the map card's
// badge said so. /api/health now carries the check.

const DEC5 = Date.parse("2026-12-05T16:00:00Z");
const row = (id: "sectional" | "tac" | "ifrlow" | "ifrhigh", edition: string | null, nowMs: number, bakes = 0) => {
  const ed = editionInfo(edition, nowMs);
  return { id, source: ed.source, edition: ed.edition, expires: ed.expires, expired: ed.expired,
    behindCurrentCycle: ed.behindCurrentCycle, currentFaaCycle: ed.currentFaaCycle, bakesPublished: bakes };
};

test("cycle health: the 2026-12-05 production state reads degraded, names every chart, the edition and the days", () => {
  const h = aeroCycleHealth((["sectional", "tac", "ifrlow", "ifrhigh"] as const).map((id) => row(id, "2026-09-03", DEC5)), DEC5);
  assert.equal(h.status, "degraded");
  assert.deepEqual(h.stale, ["sectional", "tac", "ifrlow", "ifrhigh"]);
  assert.equal(h.current_faa_cycle, "2026-10-29");
  assert.equal(h.days_expired, 37);
  assert.equal(h.own_bake_editions_published, 0);
  assert.equal(h.gates_top_level_status, false);
  assert.match(h.detail ?? "", /^4 of 4 FAA chart layers serve an edition past its 56-day cycle: 2026-09-03 \(FAA tile service, expired 2026-10-29\)/);
  assert.match(h.detail ?? "", /no edition published/);
});

test("cycle health: ok inside the cycle, degraded from the expiry day itself, unknown when the age cannot be read", () => {
  const inCycle = Date.parse("2026-10-28T23:59:00Z");
  assert.equal(aeroCycleHealth([row("sectional", "2026-09-03", inCycle)], inCycle).status, "ok");
  const expiryDay = Date.parse("2026-10-29T00:00:00Z");
  const h = aeroCycleHealth([row("sectional", "2026-09-03", expiryDay)], expiryDay);
  assert.equal(h.status, "degraded");
  assert.equal(h.days_expired, 0);
  const unv = row("ifrhigh", null, DEC5);
  const u = aeroCycleHealth([unv], DEC5);
  assert.equal(u.status, "unknown");
  assert.deepEqual(u.unverified, ["ifrhigh"]);
  assert.equal(u.editions.ifrhigh, null);
  assert.equal(aeroCycleHealth([], DEC5).status, "unknown");
  // a stale chart outranks an unreadable one
  assert.equal(aeroCycleHealth([unv, row("tac", "2026-09-03", DEC5)], DEC5).status, "degraded");
});

test("cycle health from the live service: a tile service stuck on one edition turns degraded once it expires", async () => {
  let t = Date.parse("2026-10-01T12:00:00Z");
  const svc = createAeroChartService({
    now: () => t, env: {}, tmpDir: tmpDir(), r2: { ...fakeR2(), configured: false },
    fetchImpl: fakeFetch((u) => (u.includes("?f=json") ? META("Updated with the latest charts on 09-03-2026.") : { status: 200, body: JPEG }), { urls: [] }),
  });
  for (const id of ["sectional", "tac", "ifrlow", "ifrhigh"] as const) await svc.edition(id);
  assert.equal(svc.cycleHealth().status, "ok");
  t = DEC5;
  const h = svc.cycleHealth();
  assert.equal(h.status, "degraded");
  assert.equal(h.stale.length, 4);
  assert.equal(h.days_expired, 37);
});

test("/api/health carries the chart cycle check, informational only; unmounted reads unknown", () => {
  const dir = path.dirname(new URL(import.meta.url).pathname);
  const bot = fs.readFileSync(path.join(dir, "bot.ts"), "utf8");
  assert.ok(bot.includes("checks.checks.charts = aeroChartHealth();"), "bot.ts /api/health must carry the charts check");
  const gate = fs.readFileSync(path.join(dir, "healthGate.ts"), "utf8");
  assert.ok(!/SERVING_CHECKS[^\n]*charts/.test(gate), "a stale chart must never gate a deploy");
  assert.equal(aeroChartHealth().status, "unknown");
});
