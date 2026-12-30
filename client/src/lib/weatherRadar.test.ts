import assert from "node:assert/strict";
import { test } from "node:test";
import {
  ANSWER_MS, RADAR_CELLS, RADAR_COVERAGE, RADAR_LEVEL_MAX, OLD_MS, PAUSES_MS, RADAR_IDS, RADAR_REFRESH_MS, RADAR_RETRY_MS, SILENT_MS, RADAR_TICK_MS, RADAR_TILE_PX, WeatherRadar,
  covered, newestTime, pictureUrl, radarRow, rainCells, rainInView, tileBox, type RadarState, type Row,
} from "./weatherRadar.ts";

const XML = `<Layer><Name>base_reflectivity_mosaic</Name><Layer queryable="1"><Name>conus_base_reflectivity_mosaic</Name>
<Dimension name="time" default="2026-12-30T02:20:03Z" units="ISO8601" nearestValue="1">2026-12-30T02:15:35.000Z,2026-12-30T02:20:03.000Z</Dimension></Layer>
<Layer><Name>alaska_base_reflectivity_mosaic</Name><Dimension name="time" default="2026-12-30T02:18:00Z"/></Layer></Layer>`;
const T = Date.parse("2026-12-30T02:20:03Z");

test("the picture's time is read from NOAA's own description", () => {
  assert.equal(newestTime(XML), T);
  assert.equal(newestTime("<html>busy</html>"), null);
});

test("nothing is asked where NOAA has no radar, and everything it covers is", () => {
  assert.equal(covered("nowcoast", tileBox(5, 17, 10)), false, "Europe");
  assert.equal(covered("nowcoast", tileBox(4, 4, 6)), true, "Carolinas");
  assert.equal(covered("nowcoast", [-90, 34, -80, 36]), true);
  assert.equal(covered("nowcoast", [-216, 12, -214, 14]), true, "Guam, seen from the other side of the date line");
  assert.equal(covered("nws", [-155, 60, -150, 62]), false, "the second server has the 48 states only");
  assert.equal(RADAR_COVERAGE.length, 5);
});

test("an address names one picture: the same place, the same time", () => {
  const u = new URL(pictureUrl("nowcoast", 4, 4, 6, T, "x"));
  assert.equal(u.searchParams.get("time"), "2026-12-30T02:20:03.000Z");
  assert.equal(u.searchParams.get("width"), String(RADAR_TILE_PX));
  const [w, s, e, n] = u.searchParams.get("bbox")!.split(",").map(Number);
  assert.ok(Math.abs(e - w - 2504688.54) < 1 && Math.abs(n - s - 2504688.54) < 1);
  assert.match(pictureUrl("nws", 4, 4, 6, T, "x"), /^https:\/\/opengeo\.ncep\.noaa\.gov\/.*_t=x$/);
});

test("the closest level still has several pixels for each reading of the radar", () => {
  const metres = 40075016.7 / 2 ** RADAR_LEVEL_MAX / RADAR_TILE_PX; // on the equator, more pixels further north
  assert.ok(1000 / metres > 6, `${1000 / metres} pixels a kilometre`);
});

const picture = (spots: [number, number][], size = 64) => {
  const d = new Uint8ClampedArray(size * size * 4);
  for (const [x, y] of spots) d[(y * size + x) * 4 + 3] = 255;
  return rainCells(d, size);
};
test("rain counts only where it is in the view", () => {
  const box = tileBox(4, 4, 6), rain = picture([[63, 63]]); // the south-east corner
  const p = { z: 4, x: 4, y: 6, rain }, w = (box[2] - box[0]) / RADAR_CELLS, h = (box[3] - box[1]) / RADAR_CELLS;
  assert.equal(rainInView([p], [box[2] - w / 2, box[1], box[2], box[1] + h / 2]), true);
  assert.equal(rainInView([p], [box[0] + 1, box[3] - 3, box[0] + 3, box[3] - 1]), false);
  assert.equal(rainInView([p], [10, 45, 12, 47]), null, "no picture there");
  assert.equal(rainInView([{ ...p, rain: null }], box), false);
  // a closer picture knows better than a wide one
  assert.equal(rainInView([p, { z: 5, x: 9, y: 13, rain: picture([]) }], [box[2] - w / 2, box[1], box[2] - w / 4, box[1] + h / 2]), false);
});

const state = (o: Partial<RadarState>): RadarState => ({ server: "nowcoast", time: T, ok: 4, failed: 0, waiting: false, stuck: false, rain: true, inCoverage: true, ...o });
test("the row says how it is", () => {
  const at = new Date(T).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const say = (o: Partial<RadarState>) => radarRow(state(o), T + 120_000);
  assert.deepEqual(say({}), { status: "active", note: `NOAA's picture of ${at} · US only` });
  assert.match(say({ rain: false }).note, /^no rain in this view · /);
  assert.equal(say({ ok: 0, waiting: true }).status, "loading");
  assert.equal(say({ ok: 0, failed: 3 }).status, "error");
  assert.match(say({ failed: 2 }).note, /2 pieces didn't load, trying again/);
  assert.match(say({ stuck: true }).note, /a newer one doesn't load yet/);
  assert.match(say({ inCoverage: false, ok: 0 }).note, /no US radar in this view/);
  assert.match(say({ server: "nws", time: null }).note, /National Weather Service/);
  assert.match(radarRow(state({}), T + 30 * 3_600_000).note, /Dec (29|30)/, "a picture of another day says which day");
});

// ── the layer on a map that only keeps the books ──
type Answer = (u: URL) => "rain" | "dry" | "down" | "silent";
type L = { id: string; type: string; source?: string; paint?: Record<string, unknown> };
function bench(over: L[] = [{ id: "photo", type: "raster" }, { id: "roads", type: "line" }, { id: "names", type: "symbol" }], first: Answer = () => "rain") {
  let layers = [...over], now = T + 60_000;
  const sources = new Map<string, { tiles: string[] }>(), polls: { f: () => unknown; ms: number; at: number }[] = [], rows: Row[] = [], asked: string[] = [];
  let view = [-84, 33, -78, 37];
  let handler: ((p: { url: string }, a: AbortController) => Promise<{ data: unknown }>) | null = null;
  const loads = new Map<string, Promise<unknown>[]>(), moves: string[] = [];
  const place = (l: L, before?: string) => { const i = before ? layers.findIndex((x) => x.id === before) : -1; if (i < 0) layers.push(l); else layers.splice(i, 0, l); };
  const map = {
    get style() { return { _order: layers.map((l) => l.id), _layers: Object.fromEntries(layers.map((l) => [l.id, l])) }; },
    getSource: (id: string) => sources.get(id),
    addSource: (id: string, s: { tiles: string[] }) => { sources.set(id, s); pull(id, 4, 4, 6); },
    removeSource: (id: string) => { assert.ok(!layers.some((l) => l.source === id), "layer first"); sources.delete(id); },
    getLayer: (id: string) => layers.find((l) => l.id === id),
    addLayer: (l: L, before?: string) => place(l, before),
    removeLayer: (id: string) => { layers = layers.filter((l) => l.id !== id); },
    moveLayer: (id: string, before?: string) => { moves.push(id); const l = layers.find((x) => x.id === id)!; layers = layers.filter((x) => x !== l); place(l, before); },
    setPaintProperty: (id: string, k: string, v: unknown) => { (layers.find((l) => l.id === id)!.paint ??= {})[k] = v; },
    isSourceLoaded: () => true,
    getBounds: () => ({ getWest: () => view[0], getSouth: () => view[1], getEast: () => view[2], getNorth: () => view[3] }),
  };
  const config = { MAX_PARALLEL_IMAGE_REQUESTS: 32, MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME: 8 };
  let removed = 0, answer = first;
  const pull = (id: string, z: number, x: number, y: number, stop = new AbortController()) => {
    const url = sources.get(id)!.tiles[0].replace("{z}", `${z}`).replace("{x}", `${x}`).replace("{y}", `${y}`);
    const p = handler!({ url }, stop); p.catch(() => undefined);
    loads.set(id, [...(loads.get(id) ?? []), p]);
    return p;
  };
  const radar = new WeatherRadar({
    map: map as never, maplibre: { config, addProtocol: (_n, f) => { handler = f; }, removeProtocol: () => { removed++; } },
    onRow: (r) => rows.push(r), now: () => now, blank: async () => "blank",
    unpack: async (b) => ({ image: "picture", rain: picture((await b.text()) === "rain" ? Array.from({ length: 4096 }, (_, i) => [i % 64, i >> 6]) : []) }),
    fetch: (async (u: string, o: { signal: AbortSignal }) => {
      const url = new URL(u);
      if (url.searchParams.get("request") === "GetCapabilities") return answer(url) === "down" ? new Response("", { status: 503 }) : new Response(XML);
      asked.push(u);
      const a = answer(url);
      if (a === "down") return new Response("<ServiceException/>", { status: 200, headers: { "content-type": "text/xml" } });
      if (a === "silent") return new Promise((_, no) => o.signal.addEventListener("abort", () => no(new Error("aborted"))));
      return new Response(a, { headers: { "content-type": "image/png" } });
    }) as never,
    poll: ((f: () => unknown, ms: number) => { const p = { f, ms, at: now + ms }; polls.push(p); return () => polls.splice(polls.indexOf(p), 1); }) as never,
  }, 60);
  return {
    radar, rows, asked, moves, config, pull, polls, sources, map, stopped: () => removed,
    ids: () => layers.map((l) => l.id), layer: (id: string) => layers.find((l) => l.id === id), put: (l: L, before?: string) => place(l, before), wipe: () => { layers = [...over]; sources.clear(); },
    say: (f: typeof answer) => { answer = f; }, look: (v: number[]) => { view = v; }, note: () => rows.at(-1)!.note, row: () => rows.at(-1)!,
    /** time passes, a second at a time, and what was asked is answered */
    async pass(ms: number, t: { mock: { timers: { tick(ms: number): void } } }) {
      for (let done = 0; done < ms; done += RADAR_TICK_MS) {
        now += RADAR_TICK_MS; t.mock.timers.tick(RADAR_TICK_MS);
        for (let i = 0; i < 12; i++) await Promise.resolve();
        await new Promise((ok) => setImmediate(ok));
        for (const p of [...polls]) if (now >= p.at) { p.at = now + p.ms; p.f(); }
        for (let i = 0; i < 12; i++) await Promise.resolve();
        await new Promise((ok) => setImmediate(ok));
      }
    },
  };
}
const clock = (t: { mock: { timers: { enable(o: object): void } } }) => t.mock.timers.enable({ apis: ["setTimeout"] });

test("rain shows, over the ground's colours and under every line and name", async (t) => {
  clock(t);
  const b = bench();
  assert.equal(b.rows[0].status, "loading");
  await b.pass(2000, t);
  assert.deepEqual(b.ids(), ["photo", RADAR_IDS[0], "roads", "names"]);
  assert.match(b.note(), /NOAA's picture of .* · US only/);
  // a heat or city-lights layer switched on later goes in above it: the rain comes back on top, once
  b.put({ id: "city-lights", type: "raster" }, "roads");
  await b.pass(3000, t);
  assert.deepEqual(b.ids(), ["photo", "city-lights", RADAR_IDS[0], "roads", "names"]);
  assert.equal(b.moves.length, 1);
  b.radar.dispose();
});

test("outside the US nothing is asked, and the row says why it is empty", async (t) => {
  clock(t);
  const b = bench();
  await b.pass(1000, t);
  const n = b.asked.length;
  assert.deepEqual(await b.pull(RADAR_IDS[0], 5, 17, 10), { data: "blank" });
  assert.equal(b.asked.length, n);
  b.look([5, 45, 10, 50]);
  await b.pass(1000, t);
  assert.match(b.note(), /no US radar in this view/);
  b.radar.dispose();
});

test("no rain in view is said, not left to guess", async (t) => {
  clock(t);
  const b = bench(undefined, () => "dry");
  await b.pass(2000, t);
  assert.match(b.note(), /no rain in this view/);
  b.radar.dispose();
});

test("a newer picture takes over only when it is there; the old one stays until then", async (t) => {
  clock(t);
  const b = bench();
  await b.pass(2000, t);
  let slow = false;
  b.say((u) => { slow = u.searchParams.get("request") === "GetMap"; return slow ? "silent" : "rain"; });
  const p = b.pull(RADAR_IDS[0], 4, 3, 6); p.catch(() => undefined); // a hole, so the same time is worth asking again
  await b.pass(50_000, t);
  assert.match(b.note(), /one piece didn't load/);
  await b.pass(RADAR_RETRY_MS, t);
  assert.ok(b.layer(RADAR_IDS[0]) && b.layer(RADAR_IDS[1]), "both sets there while the new one loads");
  assert.equal(b.layer(RADAR_IDS[1])!.paint!["raster-opacity"], 0);
  assert.equal(b.layer(RADAR_IDS[0])!.paint!["raster-opacity"], 0.6);
  b.say(() => "rain");
  await b.pass(ANSWER_MS + 4000, t);
  assert.equal(b.layer(RADAR_IDS[0]), undefined);
  assert.equal(b.layer(RADAR_IDS[1])!.paint!["raster-opacity"], 0.6);
  assert.match(b.note(), /US only/);
  b.radar.setOpacity(30);
  assert.equal(b.layer(RADAR_IDS[1])!.paint!["raster-opacity"], 0.3);
  b.radar.dispose();
});

test("nothing new at NOAA: nothing is asked again", async (t) => {
  clock(t);
  const b = bench();
  await b.pass(2000, t);
  const n = b.asked.length;
  await b.pass(RADAR_REFRESH_MS * 2, t);
  assert.equal(b.asked.length, n);
  b.radar.dispose();
});

const FAILS = PAUSES_MS[0] + PAUSES_MS[1] + 3000; // three tries for one picture
const down: Answer = (u) => u.hostname === "nowcoast.noaa.gov" ? "down" : "rain";
test("nowCOAST down: the Weather Service's picture shows within seconds, and nowCOAST's again when it is back", async (t) => {
  clock(t);
  const b = bench(undefined, down);
  await b.pass(FAILS + 3000, t);
  assert.match(b.note(), /National Weather Service/);
  await b.pass(RADAR_REFRESH_MS + FAILS + 5000, t); // still down: a newer one from the same place
  assert.match(b.note(), /National Weather Service/);
  assert.equal(b.asked.filter((u) => u.includes("opengeo")).length, 2);
  b.say(() => "rain");
  await b.pass(RADAR_REFRESH_MS + 5000, t);
  assert.match(b.note(), /NOAA's picture of/);
  b.radar.dispose();
});

test("nowCOAST says nothing at all: the other server is asked without waiting for every try to run out", async (t) => {
  clock(t);
  const b = bench(undefined, (u) => u.hostname === "nowcoast.noaa.gov" ? "silent" : "rain");
  await b.pass(SILENT_MS + 5000, t);
  assert.match(b.note(), /National Weather Service/);
  b.radar.dispose();
});

test("nowCOAST stops while its picture is up: that one stays for a quarter of an hour, then the other server's shows", async (t) => {
  clock(t);
  const b = bench();
  await b.pass(2000, t);
  b.say(down);
  await b.pass(RADAR_REFRESH_MS + FAILS + 5000, t);
  assert.match(b.note(), /NOAA's picture of .* · a newer one doesn't load yet/);
  await b.pass(OLD_MS + RADAR_REFRESH_MS, t);
  assert.match(b.note(), /National Weather Service/);
  b.radar.dispose();
});

test("neither answers: the row turns red, and it goes on trying", async (t) => {
  clock(t);
  const b = bench(undefined, () => "down");
  await b.pass(FAILS * 2 + 5000, t);
  assert.equal(b.row().status, "error");
  const n = b.asked.length;
  await b.pass(RADAR_RETRY_MS * 2, t);
  assert.ok(b.asked.length > n && b.asked.length < n + 10, "again, but not in a rush");
  b.say(() => "rain");
  await b.pass(RADAR_RETRY_MS + 5000, t);
  assert.equal(b.row().status, "active");
  b.radar.dispose();
});

test("a slow NOAA holds up no other layer's pictures", async (t) => {
  clock(t);
  const b = bench(); b.say(() => "silent");
  const stop = new AbortController(), p = b.pull(RADAR_IDS[0], 4, 3, 6, stop); p.catch(() => undefined);
  assert.ok(b.config.MAX_PARALLEL_IMAGE_REQUESTS > 32 && b.config.MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME > 8);
  stop.abort();
  await b.pass(SILENT_MS, t);
  await assert.rejects(p, { name: "AbortError" });
  b.radar.dispose();
  await b.pass(5000, t);
  assert.deepEqual(b.config, { MAX_PARALLEL_IMAGE_REQUESTS: 32, MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME: 8 });
});

test("a style rebuild puts it back; switching it off leaves nothing", async (t) => {
  clock(t);
  const b = bench();
  await b.pass(2000, t);
  b.wipe();
  await b.pass(1000, t);
  assert.ok(b.layer(RADAR_IDS[0]));
  b.radar.dispose(); b.radar.dispose();
  assert.deepEqual(b.ids(), ["photo", "roads", "names"]);
  assert.equal(b.sources.size, 0);
  assert.equal(b.polls.length, 0);
  assert.equal(b.stopped(), 1);
});
