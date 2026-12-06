// GET /api/data/aircraft, driven over HTTP (2026-12-06).
//
// The handler lived in registerRoutes' closure and could only be pinned by
// reading its source. It is now mounted here in a real Express app: the real
// handler, cache, in-flight slots, provider chain (fetchDiscs), row mapper and
// envelope, with stand-in providers answering in place of the three networks
// and a recorder in place of the archive. Nothing here reaches a network.
import { test } from "node:test";
import assert from "node:assert/strict";
import express from "express";
import type { AddressInfo } from "node:net";
import { registerAircraftViewportRoute, type AircraftViewportDeps, type AircraftViewportHandle } from "./aircraftViewportRoute";
import { UpstreamGovernor } from "./adsbGovernor";
import { mapPointAircraft, planDiscs, tilingEnvelope } from "./aircraftTiling";
import { resetProviderEvents, setProviderAuditWriter, viewportOutageState } from "./providers/aircraft/providerEvents";
import type { GapFiller } from "./coverageGapFill";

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
  asked: { provider: ProviderKey; url: string }[];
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
  const backoff: Mounted["backoff"] = {};
  for (const p of o.inBackoff ?? []) backoff[p] = { failures: 1, until: Date.now() + 600_000 };
  const fetchImpl = (async (url: string) => {
    const u = String(url);
    const provider = hostOf(u);
    asked.push({ provider, url: u });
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
    ...(o.extra ?? {}),
  });
  const server = app.listen(0);
  await new Promise<void>((r) => server.once("listening", () => r()));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  return { base, handle, asked, archived, backoff, close: () => new Promise<void>((r) => server.close(() => r())) };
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

test("a cache HIT is byte for byte the finished refresh plus `cached: true`, with no provider asked again", () => quiet(async () => {
  const m = await mount();
  try {
    const first = await (await fetch(`${m.base}/api/data/aircraft?${qs(BOX[4])}`)).text();
    const cold = JSON.parse(first);
    assert.equal(first, JSON.stringify(finishedBody(BOX[4], cold.time, "adsb.lol (ADS-B, community)", "ac", "adsblol", lolUrl, NOW)));
    const askedBefore = m.asked.length;
    assert.equal(askedBefore, 4);
    const r = await fetch(`${m.base}/api/data/aircraft?${qs(BOX[4])}`);
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("cache-control"), "public, max-age=10");
    const hit = await r.text();
    assert.equal(hit, JSON.stringify({ ...cold, cached: true }), "the hit is the cached refresh with `cached: true` appended, nothing else");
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
    const tiled = await (await fetch(`${m.base}/api/data/aircraft?lamin=-85&lamax=85&lomin=-180&lomax=180`)).json();
    assert.equal(tiled.cached, undefined, "the tiled world view is a different cache entry");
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

// ── what a view with NO cached answer gets (this is what the next change alters) ──

test("a cold view waits for every disc of its plan before it answers", () => quiet(async () => {
  const m = await mount({ latencyMs: 30 });
  try {
    const body = await (await fetch(`${m.base}/api/data/aircraft?${qs(BOX[4])}`)).json();
    assert.equal(m.asked.length, 4, "all four discs had been asked when the answer went out");
    assert.equal(body.tiling.discs, 4);
    assert.equal(body.count, 12);
    assert.equal(body.partial, undefined);
  } finally { await m.close(); }
}));

test("when no provider can be asked a cold view gets 502 `aircraft feed unavailable`, never cached, and the outage is recorded once", () => quiet(async () => {
  // the 2026-12-04 shape: adsb.lol held by its daily quota, both others in backoff
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const h: Record<string, string> = { "x-ratelimit-limit": "500", "x-ratelimit-remaining": "239", "x-ratelimit-reset": "3600" };
  g.noteQuota({ get: (n: string) => h[n] ?? null }, Date.now(), 200);
  const m = await mount({ governor: g, inBackoff: ["airplaneslive", "adsbfi"] });
  try {
    for (let i = 0; i < 3; i++) {
      const r = await fetch(`${m.base}/api/data/aircraft?${qs(BOX[1])}`);
      assert.equal(r.status, 502);
      assert.equal(r.headers.get("cache-control"), "no-store");
      assert.deepEqual(await r.json(), {
        error: "aircraft feed unavailable: adsblol held by its daily quota | airplaneslive in backoff | adsbfi in backoff",
        aircraft: [],
      });
    }
    assert.equal(m.asked.length, 0, "nobody could be asked");
    const o = viewportOutageState();
    assert.equal(o.active, true);
    assert.equal(o.requests_without_live_answer, 3);
    assert.equal(o.outages_total, 1, "three refused requests, one outage");
  } finally { await m.close(); }
}));
