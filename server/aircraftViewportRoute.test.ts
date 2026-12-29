// GET /api/data/aircraft, driven over HTTP (2026-12-06).
//
// The handler lived in registerRoutes' closure and could only be pinned by
// reading its source. It is now mounted here in a real Express app: the real
// handler, cache, in-flight slots, provider chain (fetchDiscs), row mapper and
// envelope, with stand-in providers answering in place of the three networks
// and a recorder in place of the archive. Nothing here reaches a network.
//
// What the route holds for a view comes from a real GlobalSnapshot fed by the
// real fix bus, exactly as in production: every disc a stand-in provider
// answers is published by fetchDiscs and lands in it.
import { test } from "node:test";
import assert from "node:assert/strict";
import express from "express";
import type { AddressInfo } from "node:net";
import { registerAircraftViewportRoute, type AircraftViewportDeps, type AircraftViewportHandle } from "./aircraftViewportRoute";
import { UpstreamGovernor } from "./adsbGovernor";
import { mapPointAircraft, planDiscs, tilingEnvelope } from "./aircraftTiling";
import { resetProviderEvents, setProviderAuditWriter, viewportOutageState } from "./providers/aircraft/providerEvents";
import type { GapFiller } from "./coverageGapFill";
import { GlobalSnapshot } from "./globalSnapshot";
import { publishFixes, subscribeFixes } from "./aircraftFixBus";
import { PARTIAL_RETRY_AFTER_MS } from "./aircraftViewportFirst";
import { ProviderBudget } from "./providers/aircraft/budget";

/** one box per plan size (aircraftTiling.planDiscs) */
export const BOX = {
  1: { lamin: 39.5, lamax: 40.5, lomin: -75.5, lomax: -74.5 },
  4: { lamin: 36, lamax: 44, lomin: -84, lomax: -72 },
  8: { lamin: 25, lamax: 50, lomin: -125, lomax: -65 },
} as const;
export const qs = (b: { lamin: number; lamax: number; lomin: number; lomax: number }) =>
  `lamin=${b.lamin}&lamax=${b.lamax}&lomin=${b.lomin}&lomax=${b.lomax}`;

export type ProviderKey = "adsblol" | "airplaneslive" | "adsbfi";
const hostOf = (url: string): ProviderKey =>
  url.includes("api.adsb.lol") ? "adsblol" : url.includes("api.airplanes.live") ? "airplaneslive" : "adsbfi";
/** the disc centre a provider URL asks for */
function centreOf(url: string): { lat: number; lon: number } {
  const m = /point\/(-?[\d.]+)\/(-?[\d.]+)\//.exec(url) ?? /lat\/(-?[\d.]+)\/lon\/(-?[\d.]+)\//.exec(url);
  if (!m) throw new Error(`not a disc URL: ${url}`);
  return { lat: Number(m[1]), lon: Number(m[2]) };
}
/** what a stand-in provider answers for one disc: three aircraft at the disc's centre, in the provider's own shape */
export function providerBody(url: string, nowMs: number): Record<string, unknown> {
  const c = centreOf(url);
  const who = hostOf(url);
  const tag = `${Math.abs(Math.round(c.lat * 10))}${Math.abs(Math.round(c.lon * 10))}`.slice(0, 4).padStart(4, "0");
  const rows = [0, 1, 2].map((i) => ({
    hex: `${"abc"[i]}${tag}${i}`.slice(0, 6), flight: `TST${tag}${i} `, r: `N${tag}${i}`, t: "B738", category: "A3",
    lat: c.lat + i * 0.01, lon: c.lon + i * 0.01, alt_baro: 30000 + i * 1000, gs: 400 + i, track: 90 + i, baro_rate: 0,
    nic: 8, nac_p: 10, sil: 3, version: 2, type: "adsb_icao", seen_pos: 0.5 + i,
  }));
  // adsb.fi answers under `aircraft` with `now` in seconds; the other two under `ac` with `now` in ms
  return who === "adsbfi" ? { now: nowMs / 1000, aircraft: rows } : { now: nowMs, ac: rows };
}

export interface Mounted {
  base: string;
  handle: AircraftViewportHandle;
  /** every provider request, in order */
  asked: { provider: ProviderKey; url: string; at: number }[];
  /** the worldwide snapshot's stand-in: a real GlobalSnapshot on the real fix bus */
  snapshot: GlobalSnapshot;
  /** what was handed to the archive */
  archived: unknown[][];
  /** the route's backoff table (as routes.ts keeps it) */
  backoff: Record<string, { failures: number; until: number }>;
  close: () => Promise<void>;
}

export interface MountOptions {
  /** HTTP status each provider answers with (default 200), or a function of the URL */
  status?: Partial<Record<ProviderKey, number | ((url: string) => number)>>;
  /** ms each provider takes to answer (default 0) */
  latencyMs?: number;
  governor?: UpstreamGovernor;
  /** providers already in backoff when the test starts */
  inBackoff?: ProviderKey[];
  extra?: Partial<AircraftViewportDeps>;
}

/** Mount the real route in an Express app with stand-in providers. */
export async function mount(o: MountOptions = {}): Promise<Mounted> {
  const asked: Mounted["asked"] = [];
  const archived: unknown[][] = [];
  const snapshot = new GlobalSnapshot();
  const unsubscribe = subscribeFixes((b) => snapshot.ingest(b, Date.now()));
  const backoff: Mounted["backoff"] = {};
  for (const p of o.inBackoff ?? []) backoff[p] = { failures: 1, until: Date.now() + 600_000 };
  const fetchImpl = (async (url: string) => {
    const u = String(url);
    const provider = hostOf(u);
    asked.push({ provider, url: u, at: Date.now() });
    if (o.latencyMs) await new Promise((r) => setTimeout(r, o.latencyMs));
    const s = o.status?.[provider];
    const status = typeof s === "function" ? s(u) : s ?? 200;
    return { ok: status === 200, status, headers: { get: () => null }, json: async () => providerBody(u, Date.now()) };
  }) as unknown as typeof fetch;
  // the gap-fill is its own path with its own tests: here it adds nothing
  const noGapFill: GapFiller = {
    fillDisc: async (_plan, primary) => ({ aircraft: primary, added: 0 }),
    fetchHex: async () => [],
    stats: () => ({ disc_requests: 0, hex_requests: 0, rows_added: 0, skipped_rate: 0, errors: 0, last_error: null, skipped_licence: 0 }),
  };
  const app = express();
  const handle = registerAircraftViewportRoute(app, {
    sites: [],
    backoffActive: (p) => (backoff[p]?.until || 0) > Date.now(),
    backoffBump: (p) => {
      const b = (backoff[p] ||= { failures: 0, until: 0 });
      b.failures++;
      b.until = Date.now() + Math.min(15 * 60_000, 30_000 * 2 ** (b.failures - 1));
    },
    backoffClear: (p) => { backoff[p] = { failures: 0, until: 0 }; },
    backoffUntil: (p) => backoff[p]?.until ?? 0,
    fetchImpl,
    governor: o.governor ?? new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 100 }),
    env: {} as NodeJS.ProcessEnv,
    gapFill: noGapFill,
    archiveAircraft: (aircraft) => { archived.push(aircraft); },
    heldRows: (bbox) => snapshot.rows({ bbox }),
    ...(o.extra ?? {}),
  });
  const server = app.listen(0);
  await new Promise<void>((r) => server.once("listening", () => r()));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  return {
    base, handle, asked, snapshot, archived, backoff,
    close: () => new Promise<void>((r) => { unsubscribe(); server.close(() => r()); }),
  };
}

/** Put `ages.length` aircraft into the snapshot through the fix bus, the way
 *  the worldwide sweep does: one per age (seconds), at the box's centre. */
export function hold(box: { lamin: number; lamax: number; lomin: number; lomax: number }, agesS: number[], provider = "adsbfi"): string[] {
  const lat = (box.lamin + box.lamax) / 2;
  const lon = (box.lomin + box.lomax) / 2;
  const now = Date.now();
  const aircraft = agesS.map((age, i) => ({
    icao24: `5e${i.toString(16).padStart(4, "0")}`, callsign: `HLD${i}`, registration: `N5E${i}`, lat: lat + i * 0.02, lon,
    altitude_m: 10_000, on_ground: false, velocity_ms: 230, heading: 270, type: "A320", category: "A3", seen_pos: age,
  }));
  publishFixes({ provider, origin: "sweep-failover", aircraft, fetchedAt: now, upstreamNowMs: now });
  return aircraft.map((a) => a.icao24);
}

interface Polled { status: number; text: string; body: Record<string, any>; cacheControl: string | null; retryAfter: string | null }
async function get(url: string): Promise<Polled> {
  const r = await fetch(url);
  const text = await r.text();
  return { status: r.status, text, body: JSON.parse(text), cacheControl: r.headers.get("cache-control"), retryAfter: r.headers.get("retry-after") };
}
/** poll as a map does until the answer is no longer partial; every answer on the way is returned */
async function pollUntilFinished(url: string, everyMs = 40, maxMs = 6_000): Promise<Polled[]> {
  const seen: Polled[] = [];
  for (const t0 = Date.now(); Date.now() - t0 < maxMs;) {
    const r = await get(url);
    seen.push(r);
    if (r.status !== 200 || !r.body.partial) return seen;
    await new Promise((res) => setTimeout(res, everyMs));
  }
  throw new Error(`still partial after ${maxMs} ms`);
}

/** silence the module's console lines and start from clean provider-event state */
export async function quiet<T>(fn: () => Promise<T>): Promise<T> {
  const orig = console.error;
  console.error = () => {};
  resetProviderEvents();
  setProviderAuditWriter(null);
  try { return await fn(); } finally { console.error = orig; resetProviderEvents(); }
}

/** the body main's handler builds for a finished refresh of `box` answered by `provider` (key order included) */
export function finishedBody(box: { lamin: number; lamax: number; lomin: number; lomax: number }, time: number, label: string, arr: "ac" | "aircraft", providerKey: string, urlOf: (lat: number, lon: number, r: number) => string, nowMs: number) {
  const plan = planDiscs(box.lamin, box.lamax, box.lomin, box.lomax);
  const seen = new Set<string>();
  const aircraft: unknown[] = [];
  for (const c of plan.centers) {
    for (const a of mapPointAircraft(providerBody(urlOf(c.lat, c.lon, plan.radiusNm), nowMs), arr, providerKey)) {
      if (seen.has(a.icao24)) continue;
      seen.add(a.icao24);
      aircraft.push(a);
    }
  }
  return { source: label, kind: "raw", time, ...tilingEnvelope(plan, plan.centers.length, false), count: aircraft.length, aircraft };
}
const lolUrl = (la: number, lo: number, r: number) => `https://api.adsb.lol/v2/point/${la.toFixed(3)}/${lo.toFixed(3)}/${r}`;
const fiUrl = (la: number, lo: number, r: number) => `https://opendata.adsb.fi/api/v2/lat/${la.toFixed(3)}/lon/${lo.toFixed(3)}/dist/${r}`;
/** `now` is the only field of a provider body that depends on the clock, and no mapped row carries it */
const NOW = 1_800_000_000_000;

test("a finished refresh: 200, the envelope and rows exactly as the handler has always built them, cacheable for 10 s", () => quiet(async () => {
  const m = await mount();
  try {
    const r = await fetch(`${m.base}/api/data/aircraft?${qs(BOX[1])}`);
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("cache-control"), "public, max-age=10");
    const text = await r.text();
    const body = JSON.parse(text);
    assert.ok(Number.isInteger(body.time), "a finished refresh's time is a whole second");
    assert.equal(text, JSON.stringify(finishedBody(BOX[1], body.time, "adsb.lol (ADS-B, community)", "ac", "adsblol", lolUrl, NOW)), "byte for byte");
    assert.deepEqual(m.asked.map((a) => a.provider), ["adsblol"], "one disc, the first provider of the chain");
    assert.equal(body.count, 3);
    assert.equal(body.coverage, "full");
    assert.deepEqual(body.tiling, { discs: 1, needed: 1, cappedAt: 8, bboxCovered: true });
    assert.equal(m.archived.length, 1, "the refresh's rows went to the archive once");
    assert.equal((m.archived[0] as unknown[]).length, 3);
  } finally { await m.close(); }
}));

// BACKWARD COMPATIBILITY. `finishedBody` builds, key for key, the body main's
// handler sends for a finished refresh; the commit that moved the handler here
// unchanged proved it against that handler byte for byte (cold answer and
// cache hit). The same builder is the expectation below, so a cache hit is
// still exactly what main returns today.
test("a cache HIT is byte for byte what main returns: the finished refresh plus `cached: true`, with no provider asked again", () => quiet(async () => {
  const m = await mount();
  try {
    const polls = await pollUntilFinished(`${m.base}/api/data/aircraft?${qs(BOX[4])}`);
    const cold = { ...polls[polls.length - 1].body };
    assert.equal(cold.cached, true, "the refresh landed in the cache while nobody waited for it");
    delete cold.cached;
    assert.equal(JSON.stringify(cold), JSON.stringify(finishedBody(BOX[4], cold.time, "adsb.lol (ADS-B, community)", "ac", "adsblol", lolUrl, NOW)));
    const askedBefore = m.asked.length;
    assert.equal(askedBefore, 4, "one request per disc, however many polls arrived meanwhile");
    const r = await fetch(`${m.base}/api/data/aircraft?${qs(BOX[4])}`);
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("cache-control"), "public, max-age=10");
    const hit = await r.text();
    assert.equal(hit, JSON.stringify({ ...finishedBody(BOX[4], cold.time, "adsb.lol (ADS-B, community)", "ac", "adsblol", lolUrl, NOW), cached: true }),
      "the hit is the finished refresh with `cached: true` appended, nothing else: no partial marker, no new key");
    assert.equal(r.headers.get("retry-after"), null);
    assert.equal(m.asked.length, askedBefore, "a hit inside the 30 s window asks nobody");
    // the delta shortcut: a client that already holds this snapshot gets three fields
    const same = await (await fetch(`${m.base}/api/data/aircraft?${qs(BOX[4])}&since=${cold.time}`)).text();
    assert.equal(same, JSON.stringify({ unchanged: true, time: cold.time, count: cold.count }));
    // the viewport filter narrows the rows and says so, as before
    const filtered = await (await fetch(`${m.base}/api/data/aircraft?${qs(BOX[4])}&bbox=-80,36,-76,40`)).json();
    assert.ok(filtered.count < cold.count && filtered.count >= 0);
    assert.equal(filtered.cached, true);
  } finally { await m.close(); }
}));

test("the chain falls through in order: adsb.lol failing, airplanes.live refusing, adsb.fi answers; the two that failed are in backoff", () => quiet(async () => {
  const m = await mount({ status: { adsblol: 503, airplaneslive: 403 } });
  try {
    const text = await (await fetch(`${m.base}/api/data/aircraft?${qs(BOX[1])}`)).text();
    const body = JSON.parse(text);
    assert.equal(text, JSON.stringify(finishedBody(BOX[1], body.time, "adsb.fi (ADS-B, community)", "aircraft", "adsbfi", fiUrl, NOW)));
    assert.deepEqual(m.asked.map((a) => a.provider), ["adsblol", "airplaneslive", "adsbfi"]);
    assert.ok(m.backoff.adsblol.until > Date.now() && m.backoff.airplaneslive.until > Date.now());
    assert.equal(m.backoff.adsbfi.failures, 0);
    for (const a of body.aircraft) assert.equal(a.provider, "adsbfi");
  } finally { await m.close(); }
}));

test("no bbox = the legacy single disc around the view centre (backward compatible), cached under its own key", () => quiet(async () => {
  const m = await mount();
  try {
    const legacy = await (await fetch(`${m.base}/api/data/aircraft`)).json();
    assert.equal(m.asked.length, 1, "one point query, not a tiled plan");
    assert.equal(legacy.coverage, "partial");
    assert.match(legacy.coverage_note, /feed covers ~250nm around view center/);
    const world = `${m.base}/api/data/aircraft?lamin=-85&lamax=85&lomin=-180&lomax=180`;
    const tiled = (await get(world)).body;
    assert.equal(tiled.cached, undefined, "the tiled world view is a different cache entry");
    assert.equal(tiled.discs_total, 8);
    await pollUntilFinished(world);
    assert.equal(m.asked.length, 1 + 8);
  } finally { await m.close(); }
}));

test("the eager archive tick's entry point (fetchAircraft) runs the same chain and archives what it gets", () => quiet(async () => {
  const m = await mount();
  try {
    const data = await m.handle.fetchAircraft(33, 39, -100, -93);
    assert.equal(data.kind, "raw");
    assert.equal(m.asked.length, 1, "no bbox opt-in: one disc");
    assert.equal(m.archived.length, 1);
    assert.equal(data.count, (m.archived[0] as unknown[]).length);
  } finally { await m.close(); }
}));

// ── what a view with NO cached answer gets: first rows first (aircraftViewportFirst.ts) ──

test("COLD VIEW, ROWS HELD: 200 at once with the held rows, their ages, `partial`, and `Cache-Control: no-store`; the next poll after the discs land is the finished refresh", () => quiet(async () => {
  const m = await mount({ latencyMs: 250 });
  try {
    const hexes = hold(BOX[4], [20, 300]);
    const url = `${m.base}/api/data/aircraft?${qs(BOX[4])}`;
    const first = await get(url);
    assert.equal(first.status, 200);
    assert.equal(first.cacheControl, "no-store", "a cache must not keep a partial answer");
    assert.equal(first.retryAfter, String(Math.ceil(PARTIAL_RETRY_AFTER_MS / 1000)));
    const b = first.body;
    assert.equal(b.partial, true);
    assert.equal(b.coarse, true);
    assert.equal(b.pending_discs, 4);
    assert.equal(b.discs_total, 4);
    assert.equal(b.held_rows, 2);
    assert.equal(b.held_fresh_rows, 1);
    assert.equal(b.retry_after_ms, PARTIAL_RETRY_AFTER_MS);
    assert.equal(b.refresh_error, undefined);
    assert.equal(b.source, "held positions (adsbfi)");
    assert.equal(b.kind, "raw");
    assert.equal(b.coverage, "partial");
    assert.deepEqual(b.tiling, { discs: 0, needed: 4, cappedAt: 8, bboxCovered: false }, "built before any provider had answered (each takes 250 ms here)");
    assert.equal(b.count, 2);
    assert.ok(!Number.isInteger(b.time), "a partial answer's time is never a whole second: `since=` cannot mistake it for a finished refresh");
    // the rows: freshest first, each with its own age, the old one flagged
    assert.deepEqual(b.aircraft.map((a: { icao24: string }) => a.icao24), hexes);
    const [fresh, old] = b.aircraft;
    assert.ok(fresh.seen_pos >= 20 && fresh.seen_pos < 22, `a fix about 20 s old (${fresh.seen_pos})`);
    assert.equal(fresh.stale, false);
    assert.ok(old.seen_pos >= 300 && old.seen_pos < 302, `a fix about 300 s old (${old.seen_pos})`);
    assert.equal(old.stale, true, "over 2 minutes: flagged, and the map dims it");
    assert.ok(b.oldest_row_age_s >= 300 && b.oldest_row_age_s < 302);
    assert.equal(fresh.provider, "adsbfi");
    assert.deepEqual([fresh.callsign, fresh.registration, fresh.type, fresh.altitude_m, fresh.on_ground], ["HLD0", "N5E0", "A320", 10000, false]);
    // the keys the map already reads on a finished refresh are all on the partial one
    for (const k of ["source", "kind", "time", "coverage", "coverage_note", "tiling", "count", "aircraft"]) assert.ok(k in b, k);
    // `since=` is not honoured on a partial answer, and the viewport filter is
    const again = await get(`${url}&since=${b.time}`);
    assert.equal(again.body.unchanged, undefined);
    assert.equal(again.body.partial, true);

    // ... and the map's next polls: partial until the discs land, then the finished refresh
    const polls = await pollUntilFinished(url);
    const last = polls[polls.length - 1];
    for (const p of polls.slice(0, -1)) {
      assert.equal(p.status, 200);
      assert.equal(p.cacheControl, "no-store");
      assert.ok(p.body.held_rows >= 2, "held rows only grow while discs land");
    }
    assert.equal(last.status, 200);
    assert.equal(last.body.partial, undefined, "no partial marker once the refresh has landed");
    assert.equal(last.body.coarse, undefined);
    assert.equal(last.cacheControl, "public, max-age=10");
    assert.equal(last.retryAfter, null);
    assert.equal(last.text, JSON.stringify({ ...finishedBody(BOX[4], last.body.time, "adsb.lol (ADS-B, community)", "ac", "adsblol", lolUrl, NOW), cached: true }));
    assert.equal(last.body.count, 12);
    assert.deepEqual(last.body.tiling, { discs: 4, needed: 4, cappedAt: 8, bboxCovered: true });
    assert.equal(m.asked.length, 4, "every poll on the way joined the one refresh: four discs, four requests");
    assert.equal(m.archived.length, 1, "the finished refresh was archived once; held rows are never archived again");
  } finally { await m.close(); }
}));

test("COLD VIEW, NOTHING HELD: the answer waits for the first disc only (the view's centre), not for every disc", () => quiet(async () => {
  const m = await mount({ latencyMs: 40 });
  try {
    const url = `${m.base}/api/data/aircraft?${qs(BOX[4])}`;
    const first = await get(url);
    assert.equal(first.status, 200);
    assert.equal(first.body.partial, true);
    assert.equal(first.body.pending_discs, 3, "one disc had answered when the answer was built (the rest start 175 ms apart)");
    assert.equal(first.body.count, 3, "the centre disc's three aircraft, read back from the snapshot");
    assert.deepEqual(first.body.tiling, { discs: 1, needed: 4, cappedAt: 8, bboxCovered: false });
    assert.equal(first.body.source, "held positions (adsblol)");
    for (const a of first.body.aircraft) assert.equal(a.stale, false);
    // the centre disc is the first asked
    const plan = planDiscs(BOX[4].lamin, BOX[4].lamax, BOX[4].lomin, BOX[4].lomax);
    assert.ok(m.asked[0].url.includes(`/point/${plan.centers[0].lat.toFixed(3)}/${plan.centers[0].lon.toFixed(3)}/`));
    // THE CLIENT'S RE-ASK (no `since`: it does not advance its cursor on a
    // partial answer) is each time the whole view as far as it has got: never
    // fewer aircraft than the answer before, and in the end all of them
    const polls = await pollUntilFinished(url);
    const counts = [first.body.count, ...polls.map((p) => p.body.count)];
    for (let i = 1; i < counts.length; i++) assert.ok(counts[i] >= counts[i - 1], `each re-ask is at least as full as the last: ${counts.join(", ")}`);
    for (const p of polls) {
      assert.equal(p.body.unchanged, undefined);
      assert.equal(p.body.aircraft.length, p.body.count, "the whole view, not a delta");
      if (p.body.partial) assert.equal(p.body.count, p.body.held_rows);
    }
    const last = polls[polls.length - 1];
    assert.equal(last.body.partial, undefined);
    assert.equal(last.body.count, 12, "the fuller answer: all four discs, against the first answer's one");
    assert.ok(last.body.count > first.body.count);
    assert.equal(m.asked.length, 4);
  } finally { await m.close(); }
}));

test("`since` AND A PARTIAL ANSWER NEVER MEET: a `since` request to a view still loading gets the whole partial answer, never `unchanged`; `unchanged` is only ever said about a finished refresh", () => quiet(async () => {
  const m = await mount({ latencyMs: 40 });
  try {
    // the client holds a finished answer for the view it is leaving
    const a = await pollUntilFinished(`${m.base}/api/data/aircraft?${qs(BOX[1])}`);
    const timeA = a[a.length - 1].body.time;
    assert.ok(Number.isInteger(timeA));
    // it moves to a view with no cached answer and (worst case) sends the cursor it has
    const url = `${m.base}/api/data/aircraft?${qs(BOX[4])}`;
    const first = await get(`${url}&since=${timeA}`);
    assert.equal(first.status, 200);
    assert.equal(first.body.partial, true);
    assert.equal(first.body.unchanged, undefined, "a partial answer has no `unchanged` shortcut");
    assert.ok(Array.isArray(first.body.aircraft) && first.body.aircraft.length === first.body.count);
    assert.notEqual(String(first.body.time), String(timeA));
    // a client that DID advance its cursor on a partial answer (the map does
    // not) still gets the whole view on every re-ask: a partial `time` is
    // never a whole second, a finished refresh's always is
    let since = String(first.body.time);
    let finished: Polled | null = null;
    for (let i = 0; i < 200 && !finished; i++) {
      const r = await get(`${url}&since=${since}`);
      assert.equal(r.status, 200);
      assert.equal(r.body.unchanged, undefined, `since=${since} is a partial answer's time: it can never read as "you already have this"`);
      assert.equal(r.body.aircraft.length, r.body.count);
      if (r.body.partial) {
        assert.ok(!Number.isInteger(r.body.time));
        since = String(r.body.time);
        await new Promise((res) => setTimeout(res, 30));
      } else finished = r;
    }
    assert.ok(finished, "the refresh landed");
    assert.equal(finished!.body.count, 12);
    assert.ok(Number.isInteger(finished!.body.time));
    // only now, holding the FINISHED answer, does the shortcut apply; and it is never partial
    const same = await get(`${url}&since=${finished!.body.time}`);
    assert.deepEqual(same.body, { unchanged: true, time: finished!.body.time, count: 12 });
    assert.equal(same.body.partial, undefined);
    assert.equal(same.cacheControl, "public, max-age=10");
  } finally { await m.close(); }
}));

/** adsb.lol as production has it on 2026-12-04: 500 a day, the rest kept for the watched planes */
function quotaHeldGovernor(): UpstreamGovernor {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const h: Record<string, string> = { "x-ratelimit-limit": "500", "x-ratelimit-remaining": "239", "x-ratelimit-reset": "3600" };
  g.noteQuota({ get: (n: string) => h[n] ?? null }, Date.now(), 200);
  return g;
}
const DAY_1204 = "adsblol held by its daily quota | airplaneslive in backoff | adsbfi in backoff";

test("2026-12-04 SHAPE, SNAPSHOT HOLDS THE VIEW: 200 from the snapshot with `refresh_error` and Retry-After, not a 502; one outage recorded; live again when a provider is", () => quiet(async () => {
  const m = await mount({ governor: quotaHeldGovernor(), inBackoff: ["airplaneslive", "adsbfi"] });
  try {
    // the two backoffs end in 20 s and in 10 min
    m.backoff.airplaneslive.until = Date.now() + 20_000;
    hold(BOX[1], [15, 16, 17]);
    const url = `${m.base}/api/data/aircraft?${qs(BOX[1])}`;
    for (let i = 0; i < 3; i++) {
      const r = await get(url);
      assert.equal(r.status, 200, "the aircraft are held: this is not an outage for the viewer");
      assert.equal(r.cacheControl, "no-store");
      assert.ok(r.retryAfter === "20" || r.retryAfter === "19", `ask again when the first backoff ends, not in 2 s (${r.retryAfter})`);
      assert.equal(r.body.partial, true);
      assert.equal(r.body.coarse, true);
      assert.equal(r.body.refresh_error, DAY_1204, "the day's own message, now a field of a 200");
      assert.equal(r.body.pending_discs, 0, "nothing is pretended to be loading");
      assert.equal(r.body.retry_after_ms, Number(r.retryAfter) * 1000);
      assert.equal(r.body.count, 3);
      assert.match(r.body.coverage_note, /last-known positions only: the live refresh failed/);
      for (const a of r.body.aircraft) { assert.equal(a.stale, false); assert.ok(a.seen_pos >= 15 && a.seen_pos < 19); }
    }
    assert.equal(m.asked.length, 0, "nobody could be asked");
    const o = viewportOutageState();
    assert.equal(o.active, true, "it is still an outage for the feed, and recorded as one");
    assert.equal(o.outages_total, 1, "three answers, one outage");
    assert.equal(o.requests_without_live_answer, 3);
    assert.equal(o.last_detail, DAY_1204);
    // adsb.fi's backoff ends: the next poll's refresh reaches it, and the outage is over
    m.backoff.adsbfi.until = 0;
    const polls = await pollUntilFinished(url);
    const last = polls[polls.length - 1];
    assert.equal(last.body.partial, undefined);
    assert.equal(last.body.source, "adsb.fi (ADS-B, community)");
    assert.equal(viewportOutageState().active, false);
    assert.equal(viewportOutageState().outages_total, 1);
  } finally { await m.close(); }
}));

test("2026-12-04 SHAPE, NOTHING HELD ANYWHERE: the honest 502, never cached, with Retry-After, and the outage recorded once", () => quiet(async () => {
  const m = await mount({ governor: quotaHeldGovernor(), inBackoff: ["airplaneslive", "adsbfi"] });
  try {
    // aircraft held for ANOTHER part of the world do not count
    hold({ lamin: -34.5, lamax: -33.5, lomin: 150.5, lomax: 151.5 }, [5]);
    for (let i = 0; i < 3; i++) {
      const r = await get(`${m.base}/api/data/aircraft?${qs(BOX[1])}`);
      assert.equal(r.status, 502);
      assert.equal(r.cacheControl, "no-store");
      assert.equal(r.retryAfter, "60", "both backoffs run for 10 more minutes: the hint is capped at a minute");
      assert.deepEqual(r.body, { error: `aircraft feed unavailable: ${DAY_1204}`, retry_after_s: 60, aircraft: [] });
    }
    assert.equal(m.asked.length, 0, "nobody could be asked");
    const o = viewportOutageState();
    assert.equal(o.active, true);
    assert.equal(o.requests_without_live_answer, 3);
    assert.equal(o.outages_total, 1, "three refused requests, one outage");
  } finally { await m.close(); }
}));

// ── one request budget per provider (providers/aircraft/budget.ts), seen from the route ──

test("A VIEW LEFT WITH HOLES IS FILLED IN when it is looked at again: areas that got no turn are asked for after 5 s, not 30 s; a whole view keeps its 30 s", () => quiet(async () => {
  let turns = 2; // of four
  const budget = { acquire: async () => turns-- > 0 } as unknown as ProviderBudget;
  const m = await mount({ inBackoff: ["adsblol", "adsbfi"], extra: { budgets: (key) => (key === "airplaneslive" ? budget : null) } });
  const realNow = Date.now;
  try {
    const url = `${m.base}/api/data/aircraft?${qs(BOX[4])}`;
    const polls = await pollUntilFinished(url);
    assert.equal(polls[polls.length - 1].body.tiling.discs, 2);
    assert.equal(polls[polls.length - 1].body.coverage, "partial", "and the answer says so");
    turns = 100;
    const settle = () => new Promise((r) => setTimeout(r, 900));
    Date.now = () => realNow() + 4_000;
    await get(url); await settle();
    assert.equal(m.asked.length, 2, "inside 5 s nobody is asked");
    Date.now = () => realNow() + 6_500;
    await get(url); await settle();
    assert.equal(m.asked.length, 6);
    const whole = await get(url);
    assert.equal(whole.body.tiling.discs, 4);
    Date.now = () => realNow() + 20_000;
    await get(url); await settle();
    assert.equal(m.asked.length, 6, "whole again: the usual 30 s");
  } finally { Date.now = realNow; await m.close(); }
}));

test("A PACED PROVIDER DOES NOT DELAY FIRST ROWS: the discs go out one budget turn apart, the first answer is built after the first of them", () => quiet(async () => {
  // a provider that publishes 5 requests a second: one turn per 223 ms at 90%
  const budget = new ProviderBudget({ perSecond: 5, perMinute: null, perHour: null, perDay: null });
  // adsb.lol is in backoff, so every disc goes to airplanes.live, through its budget
  const m = await mount({ latencyMs: 20, inBackoff: ["adsblol"], extra: { budgets: (key) => (key === "airplaneslive" ? budget : null) } });
  try {
    const url = `${m.base}/api/data/aircraft?${qs(BOX[4])}`;
    const first = await get(url);
    assert.equal(first.status, 200);
    assert.equal(first.body.partial, true);
    assert.equal(first.body.pending_discs, 3, "built when one disc had answered: the budget's queue is not in front of first paint");
    assert.equal(first.body.count, 3);
    const polls = await pollUntilFinished(url, 25);
    const last = polls[polls.length - 1];
    assert.equal(last.body.count, 12);
    assert.equal(last.body.source, "airplanes.live (ADS-B, community)");
    assert.deepEqual(m.asked.map((a) => a.provider), ["airplaneslive", "airplaneslive", "airplaneslive", "airplaneslive"]);
    const st = budget.stats(Date.now());
    assert.deepEqual(st.granted, { viewport: 4 }, "each disc took one turn");
    assert.equal(budget.gapMs, 223);
    // the provider saw them one turn apart (timers may fire a few ms early), never as a burst
    const gaps = m.asked.slice(1).map((a, i) => a.at - m.asked[i].at);
    for (const g of gaps) assert.ok(g >= 223 - 10, `requests ${gaps.join(", ")} ms apart`);
  } finally { await m.close(); }
}));
