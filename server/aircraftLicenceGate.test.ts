// AIRCRAFT_MODE made binding (provider registry, 2026-12-06).
//
// The finding this closes: with billing signals present the sweep failover
// and the tracked backup switched themselves off, but the VIEWPORT CHAIN
// (routes.ts -> aircraftTiling.fetchDiscs) and the GAP-FILL
// (coverageGapFill.ts, which also answers the selected-plane lane) kept
// asking airplanes.live and adsb.fi, both non-commercial. That is the licence
// violation that blocks turning billing on.
//
// What these tests hold: in commercial mode NO path can issue a request to a
// provider that is not cleared for commercial use, the requests not sent are
// counted, non-commercial mode behaves exactly as before, and the readout
// states what the live map loses.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { UpstreamGovernor } from "./adsbGovernor";
import { fetchDiscs, planDiscs, type DiscProvider } from "./aircraftTiling";
import { createGapFiller, adsbFiDiscUrl, adsbFiHexUrl } from "./coverageGapFill";
import { FAILOVER_PROVIDERS, failoverOffReason } from "./sweepFailover";
import { trackedBackupOffReason } from "./trackedBackup";
import { startOpenSkyGlobal } from "./openskyGlobal";
import {
  AIRCRAFT_PROVIDERS, clearedForCommercialUse, commercialModeReadout, legacyCallAllowed, legacyCallDecision,
  notAskedInCommercialMode,
} from "./providers/aircraft/index";
import {
  SOURCE_READ_CACHE_MS, aircraftRowsBySource, clearAircraftSourceReader, licenceGate, licenceRefusals,
  resetLicenceRefusals, setAircraftSourceReader,
} from "./providers/aircraft/licenceGate";
import { aircraftProvidersHealth } from "./providers/aircraft/health";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 6, 12, 0, 0);
const env = (o: Record<string, string> = {}) => o as NodeJS.ProcessEnv;

/** the three ways commercial mode comes into force */
const COMMERCIAL: Record<string, string>[] = [
  { AIRCRAFT_MODE: "commercial" },
  { BILLING_ENABLED: "true" },
  { STRIPE_SECRET_KEY: "dummy" },
  { STRIPE_SECRET_KEY: "dummy", AIRCRAFT_MODE: "noncommercial" }, // the setting cannot talk billing down
];
const NONCOMMERCIAL: Record<string, string>[] = [{}, { AIRCRAFT_MODE: "noncommercial" }, { AIRCRAFT_MODE: "nonsense" }];

/** the viewport chain as routes.ts builds it: adsb.lol, airplanes.live, adsb.fi */
const CHAIN: DiscProvider[] = [
  { key: "adsblol", label: "adsb.lol (ADS-B, community)", arr: "ac", url: (la, lo, r) => `https://api.adsb.lol/v2/point/${la.toFixed(3)}/${lo.toFixed(3)}/${r}` },
  FAILOVER_PROVIDERS.find((p) => p.key === "airplaneslive")!,
  FAILOVER_PROVIDERS.find((p) => p.key === "adsbfi")!,
];

/** a fetch stand-in that records every URL asked and answers one aircraft */
function spyFetch(answer: (url: string) => { status: number; body?: unknown } = () => ({ status: 200 })) {
  const urls: string[] = [];
  const impl = (async (url: string) => {
    urls.push(String(url));
    const a = answer(String(url));
    const arr = String(url).includes("adsb.fi") ? "aircraft" : "ac";
    const body = a.body ?? { now: T0, [arr]: [{ hex: "a1b2c3", lat: 40.1, lon: -74.9, alt_baro: 30000, gs: 400, flight: "TST1" }] };
    return {
      ok: a.status >= 200 && a.status < 300, status: a.status,
      headers: { get: () => null },
      json: async () => body,
    };
  }) as unknown as typeof fetch;
  return { urls, impl };
}
const hostsAsked = (urls: string[]) => Array.from(new Set(urls.map((u) => new URL(u).host))).sort();
const UNCLEARED_HOSTS = ["api.airplanes.live", "opendata.adsb.fi", "opensky-network.org", "auth.opensky-network.org"];
const noSleep = async () => {};

/** a governor in the state production is in: 500 a day, watched planes only */
function watchedOnlyGovernor(): UpstreamGovernor {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  g.noteQuota({ get: (n: string) => ({ "x-ratelimit-limit": "500", "x-ratelimit-remaining": "239", "x-ratelimit-reset": "3600" } as Record<string, string>)[n] ?? null }, Date.now(), 200);
  return g;
}

// ── the rule ──

test("rule: non-commercial mode asks every provider a path names; commercial mode only the cleared ones", () => {
  for (const e of NONCOMMERCIAL) {
    for (const key of ["adsblol", "airplaneslive", "adsbfi", "flyitalyadsb", "somebody-new"]) {
      assert.equal(legacyCallAllowed(key, env(e)), true, `${key} ${JSON.stringify(e)}`);
    }
    // a licence that is required and not held: not asked even with nothing sold
    for (const key of ["opensky", "adsbexchange"]) {
      const d = legacyCallDecision(key, env(e));
      assert.equal(d.allowed, false, `${key} ${JSON.stringify(e)}`);
      assert.match(d.reason, /not asked in either mode until the licence is held/);
    }
  }
  for (const e of COMMERCIAL) {
    assert.equal(legacyCallAllowed("adsblol", env(e)), true, "adsb.lol (ODbL) is cleared");
    // CHANGED ASSERTION 2026-12-27: before, FlyItalyADSB was refused here because only its marketing page had been
    // read / after, its terms were read and allow commercial use on every plan, so it is cleared like adsb.lol
    assert.equal(legacyCallAllowed("flyitalyadsb", env(e)), true, "FlyItalyADSB (CC BY-SA 4.0, terms read) is cleared");
    for (const key of ["airplaneslive", "adsbfi", "opensky", "adsbexchange"]) {
      assert.equal(legacyCallAllowed(key, env(e)), false, `${key} ${JSON.stringify(e)}`);
    }
    // a provider with no row in the register is not asked: fails closed
    const unknown = legacyCallDecision("somebody-new", env(e));
    assert.equal(unknown.allowed, false);
    assert.match(unknown.reason, /not in the provider registry/);
  }
  assert.match(legacyCallDecision("adsbfi", env({ AIRCRAFT_MODE: "commercial" })).reason, /its licence is non-commercial: not asked in commercial mode \(AIRCRAFT_MODE=commercial\)/);
  assert.match(legacyCallDecision("adsbfi", env({ BILLING_ENABLED: "true" })).reason, /billing signals are present/);
  assert.match(legacyCallDecision("opensky", env({ AIRCRAFT_MODE: "commercial" })).reason, /require a licence we do not hold: not asked in either mode/);
  // a held licence is asked in both modes
  const os = AIRCRAFT_PROVIDERS.find((p) => p.key === "opensky")!;
  const held = AIRCRAFT_PROVIDERS.map((p) => (p.key === "opensky" ? { ...os, licence: { ...os.licence, held: true } } : p));
  assert.equal(legacyCallDecision("opensky", env(), held).allowed, true);
  assert.equal(legacyCallDecision("opensky", env({ BILLING_ENABLED: "true" }), held).allowed, true);
  // a commercial claim that was NOT read in the provider's own terms still does not count
  const claimOnly = AIRCRAFT_PROVIDERS.map((p) => (p.key === "flyitalyadsb" ? { ...p, licence: { ...p.licence, termsRead: false } } : p));
  const claim = legacyCallDecision("flyitalyadsb", env({ AIRCRAFT_MODE: "commercial" }), claimOnly);
  assert.equal(claim.allowed, false);
  assert.match(claim.reason, /not read in its own terms/);
});

test("rule: cleared means read-in-the-terms commercial, or a held licence; today that is adsb.lol and FlyItalyADSB", () => {
  assert.deepEqual(AIRCRAFT_PROVIDERS.filter(clearedForCommercialUse).map((p) => p.key), ["adsblol", "flyitalyadsb"]);
  assert.deepEqual(notAskedInCommercialMode().map((p) => p.key), ["airplaneslive", "adsbfi", "opensky", "adsbexchange"]);
  const os = AIRCRAFT_PROVIDERS.find((p) => p.key === "opensky")!;
  assert.equal(clearedForCommercialUse({ ...os, licence: { ...os.licence, held: true } }), true, "a held licence clears it");
});

// ── the viewport chain ──

test("viewport chain, commercial mode: no request can go to airplanes.live or adsb.fi (adsb.lol held by its quota, as in production)", async () => {
  for (const e of COMMERCIAL) {
    resetLicenceRefusals();
    const f = spyFetch();
    const plan = planDiscs(39.5, 40.5, -75.5, -74.5);
    await assert.rejects(
      fetchDiscs(plan, { providers: CHAIN, fetchImpl: f.impl, governor: watchedOnlyGovernor(), env: env(e), sleep: noSleep }),
      (err: Error) => {
        assert.match(err.message, /adsblol held by its daily quota/);
        assert.match(err.message, /airplaneslive not asked in commercial mode \(licence\)/);
        assert.match(err.message, /adsbfi not asked in commercial mode \(licence\)/);
        return true;
      },
      JSON.stringify(e),
    );
    assert.deepEqual(f.urls, [], `nothing was sent at all (${JSON.stringify(e)})`);
    assert.deepEqual(licenceRefusals(), { airplaneslive: { viewport: 1 }, adsbfi: { viewport: 1 } }, "each request not sent is counted");
  }
});

test("viewport chain, commercial mode: adsb.lol answers when its quota allows, and when it fails the chain stops there", async () => {
  // quota unknown = adsb.lol may be asked
  const ok = spyFetch();
  const plan = planDiscs(25, 50, -125, -65); // several discs
  assert.ok(plan.centers.length > 1);
  const out = await fetchDiscs(plan, {
    providers: CHAIN, fetchImpl: ok.impl, governor: new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 }),
    env: env({ BILLING_ENABLED: "true" }), sleep: noSleep,
  });
  assert.deepEqual(hostsAsked(ok.urls), ["api.adsb.lol"]);
  assert.equal(ok.urls.length, plan.centers.length);
  assert.deepEqual(out.sources, ["adsb.lol (ADS-B, community)"]);
  // adsb.lol down: in commercial mode there is no fallback, and none is faked
  resetLicenceRefusals();
  const down = spyFetch(() => ({ status: 503 }));
  await assert.rejects(fetchDiscs(planDiscs(39.5, 40.5, -75.5, -74.5), {
    providers: CHAIN, fetchImpl: down.impl, governor: new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 }),
    env: env({ AIRCRAFT_MODE: "commercial" }), sleep: noSleep,
  }), /adsblol 503/);
  assert.deepEqual(hostsAsked(down.urls), ["api.adsb.lol"]);
  for (const h of UNCLEARED_HOSTS) assert.ok(!down.urls.some((u) => u.includes(h)));
});

test("viewport chain, non-commercial mode: unchanged, it falls through to airplanes.live and then adsb.fi", async () => {
  for (const e of NONCOMMERCIAL) {
    resetLicenceRefusals();
    // adsb.lol held by its quota, airplanes.live refuses (403, as production saw), adsb.fi answers
    const f = spyFetch((u) => ({ status: u.includes("airplanes.live") ? 403 : 200 }));
    const out = await fetchDiscs(planDiscs(39.5, 40.5, -75.5, -74.5), {
      providers: CHAIN, fetchImpl: f.impl, governor: watchedOnlyGovernor(), env: env(e), sleep: noSleep,
    });
    assert.deepEqual(f.urls.map((u) => new URL(u).host), ["api.airplanes.live", "opendata.adsb.fi"], JSON.stringify(e));
    assert.deepEqual(out.sources, ["adsb.fi (ADS-B, community)"]);
    assert.deepEqual(licenceRefusals(), {}, "nothing is refused in non-commercial mode");
  }
});

test("viewport chain: an injected `licence` is honoured before backoff and before any request", async () => {
  const f = spyFetch();
  const asked: string[] = [];
  const out = await fetchDiscs(planDiscs(39.5, 40.5, -75.5, -74.5), {
    providers: CHAIN, fetchImpl: f.impl, governor: null, sleep: noSleep,
    backoffActive: (k) => { asked.push(k); return false; },
    licence: (k) => k === "adsbfi",
  });
  assert.deepEqual(asked, ["adsbfi"], "a provider the licence refuses is not even checked for backoff");
  assert.deepEqual(hostsAsked(f.urls), ["opendata.adsb.fi"]);
  assert.equal(out.discsOk, 1);
});

test("viewport chain: the route names only registered providers and does not override the gate", () => {
  const routes = fs.readFileSync(path.join(HERE, "aircraftViewportRoute.ts"), "utf8");
  const start = routes.indexOf("const PROVIDERS: DiscProvider[] = [");
  assert.ok(start > 0, "the viewport chain's provider list was not found");
  const block = routes.slice(start, routes.indexOf("];", start));
  const keys = Array.from(block.matchAll(/\{ key: "([a-z0-9]+)"/g)).map((m) => m[1]);
  assert.deepEqual(keys, ["adsblol", "airplaneslive", "adsbfi"]);
  for (const k of keys) assert.ok(AIRCRAFT_PROVIDERS.some((p) => p.key === k), `${k} has a registry spec`);
  const call = routes.slice(routes.indexOf("await fetchDiscs(plan, {"), routes.indexOf("await fetchDiscs(plan, {") + 400);
  assert.ok(call.includes("providers: PROVIDERS"), "the chain goes through fetchDiscs");
  assert.doesNotMatch(call.slice(0, call.indexOf("});")), /licence\s*:/, "the route must not replace the licence gate");
  // and fetchDiscs applies it by default
  const tiling = fs.readFileSync(path.join(HERE, "aircraftTiling.ts"), "utf8");
  assert.match(tiling, /licence = \(key: string\) => licenceGate\(key, "viewport", deps\.env\)/);
});

// ── the gap-fill (viewport gap-fill + the selected-plane lane's second source) ──

test("gap-fill, commercial mode: neither path sends adsb.fi anything, and a refusal does not use the rate slot", async () => {
  for (const e of COMMERCIAL) {
    resetLicenceRefusals();
    const f = spyFetch();
    let t = T0;
    const filler = createGapFiller({ fetchImpl: f.impl, now: () => t, enabled: true, env: env(e) });
    const plan = { centers: [{ lat: 35.214, lon: -80.943 }], radiusNm: 4 };
    const primary = [{ icao24: "a00001" }];
    const out = await filler.fillDisc(plan, primary, ["adsb.lol (ADS-B, community)"]);
    assert.equal(out.aircraft, primary, "the primary rows come back untouched");
    assert.equal(out.added, 0);
    assert.deepEqual(await filler.fetchHex("ab8c8e"), []);
    assert.deepEqual(f.urls, [], JSON.stringify(e));
    const st = filler.stats();
    assert.equal(st.skipped_licence, 2);
    assert.equal(st.disc_requests, 0);
    assert.equal(st.hex_requests, 0);
    assert.equal(st.skipped_rate, 0, "the licence is asked before the rate slot");
    assert.deepEqual(licenceRefusals(), { adsbfi: { gapfill: 1, selected: 1 } });
  }
});

test("gap-fill, non-commercial mode: unchanged (one disc request, one hex request, spaced by the rate slot)", async () => {
  resetLicenceRefusals();
  const f = spyFetch();
  let t = T0;
  const filler = createGapFiller({ fetchImpl: f.impl, now: () => t, enabled: true, env: env() });
  const plan = { centers: [{ lat: 35.214, lon: -80.943 }], radiusNm: 4 };
  const out = await filler.fillDisc(plan, [{ icao24: "a00001" }], ["adsb.lol (ADS-B, community)"]);
  assert.equal(out.added, 1);
  t += 2_000;
  await filler.fetchHex("a1b2c3");
  assert.deepEqual(f.urls, [adsbFiDiscUrl(35.214, -80.943, 4), adsbFiHexUrl("a1b2c3")]);
  assert.equal(filler.stats().skipped_licence, 0);
  assert.deepEqual(licenceRefusals(), {});
});

test("gap-fill: the licence is read at every call, so a mode that changes is obeyed at once", async () => {
  const f = spyFetch();
  let t = T0;
  const e: Record<string, string> = {};
  const filler = createGapFiller({ fetchImpl: f.impl, now: () => t, enabled: true, env: env(e) });
  await filler.fetchHex("a1b2c3");
  assert.equal(f.urls.length, 1);
  e.BILLING_ENABLED = "true";
  t += 5_000;
  await filler.fetchHex("a1b2c3");
  assert.equal(f.urls.length, 1, "no second request once billing is on");
  // the route's own filler gets the route's env (globalAircraft.ts)
  const glob = fs.readFileSync(path.join(HERE, "globalAircraft.ts"), "utf8");
  assert.ok(glob.includes("createGapFiller({ fetchImpl: deps.fetchImpl, now, enabled: gapFillEnabled(env), env })"));
});

// ── the three other legacy paths ──

test("sweep failover and tracked backup: off in commercial mode by the setting too, not only by billing", () => {
  assert.equal(failoverOffReason(env()), null);
  assert.equal(trackedBackupOffReason(env()), null);
  assert.equal(failoverOffReason(env({ AIRCRAFT_MODE: "noncommercial" })), null);
  assert.equal(trackedBackupOffReason(env({ AIRCRAFT_MODE: "noncommercial" })), null);
  assert.equal(failoverOffReason(env({ AIRCRAFT_MODE: "commercial" })), "commercial mode (AIRCRAFT_MODE=commercial): adsb.fi and airplanes.live are non-commercial");
  assert.equal(trackedBackupOffReason(env({ AIRCRAFT_MODE: "commercial" })), "commercial mode (AIRCRAFT_MODE=commercial): adsb.fi is non-commercial");
  // the billing answers are the ones they gave before
  assert.equal(failoverOffReason(env({ BILLING_ENABLED: "true" })), "billing is active: adsb.fi and airplanes.live are non-commercial");
  assert.equal(trackedBackupOffReason(env({ STRIPE_SECRET_KEY: "dummy" })), "billing is active: adsb.fi is non-commercial");
  // the ops switches still come first
  assert.equal(failoverOffReason(env({ SWEEP_FAILOVER_ENABLED: "0", AIRCRAFT_MODE: "commercial" })), "SWEEP_FAILOVER_ENABLED=0");
});

test("OpenSky: with credentials set it starts nothing in EITHER mode until a licence is held (no token request, no poll)", () => {
  const creds = { OPENSKY_CLIENT_ID: "id", OPENSKY_CLIENT_SECRET: "s" };
  for (const e of [...COMMERCIAL, ...NONCOMMERCIAL]) {
    const f = spyFetch();
    const h = startOpenSkyGlobal({ env: env({ ...creds, ...e }), fetchImpl: f.impl });
    const st = h.status();
    assert.equal(st.enabled, false, JSON.stringify(e));
    assert.match(st.reason!, /credentials are set, but OpenSky is not asked: its terms require a licence we do not hold: not asked in either mode/);
    h.stop();
    assert.deepEqual(f.urls, []);
  }
  // without credentials the answer is the old one (production today: nothing changes there)
  const none = startOpenSkyGlobal({ env: env(), fetchImpl: spyFetch().impl });
  assert.match(none.status().reason!, /OPENSKY_CLIENT_ID \/ OPENSKY_CLIENT_SECRET not set/);
  // the registry holds no licence today, and only a human's edit of the spec changes that
  assert.equal(AIRCRAFT_PROVIDERS.find((p) => p.key === "opensky")!.licence.held, false);
  const src = fs.readFileSync(path.join(HERE, "openskyGlobal.ts"), "utf8");
  assert.ok(src.indexOf("legacyCallDecision(OPENSKY_PROVIDER_KEY, env)") < src.indexOf("new TokenCache("), "the licence is asked before any token is requested");
});

test("every server module that names an uncleared provider's host is one of the seven gated paths", () => {
  const hostRe = /api\.airplanes\.live|opendata\.adsb\.fi|opensky-network\.org/;
  const naming = fs.readdirSync(HERE)
    .filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts"))
    .filter((f) => hostRe.test(fs.readFileSync(path.join(HERE, f), "utf8")))
    .sort();
  // CHANGED ASSERTION 2026-12-28: cltGround.ts (one airport, for its landings) is the sixth, behind the same gate
  // CHANGED ASSERTION 2026-12-29: usFeedCheck.ts (four measuring rounds, off by default) is the seventh, behind the same gate
  assert.deepEqual(naming, ["aircraftViewportRoute.ts", "cltGround.ts", "coverageGapFill.ts", "openskyGlobal.ts", "sweepFailover.ts", "trackedBackup.ts", "usFeedCheck.ts"],
    "a new caller of airplanes.live, adsb.fi or OpenSky must go through the licence gate and be added here");
  const gate: Record<string, RegExp> = {
    "cltGround.ts": /legacyCallAllowed\(GROUND_PROVIDER, env\)/,
    "coverageGapFill.ts": /licenceGate\(GAPFILL_PROVIDER, path, deps\.env\)/,
    "openskyGlobal.ts": /legacyCallDecision\(OPENSKY_PROVIDER_KEY, env\)/,
    "aircraftViewportRoute.ts": /await fetchDiscs\(plan, \{/, // gated inside fetchDiscs (test above)
    "sweepFailover.ts": /legacyCallAllowed\(p\.key, env\)/,
    "usFeedCheck.ts": /legacyCallAllowed\(FI_KEY, env\)/,
    "trackedBackup.ts": /legacyCallAllowed\(TRACKED_BACKUP_PROVIDER, env\)/,
  };
  for (const f of naming) assert.match(fs.readFileSync(path.join(HERE, f), "utf8"), gate[f], `${f} passes the gate`);
});

// ── the counter and the snapshot reader ──

test("licence gate: refusals are counted per provider and path; allowed calls are not", () => {
  resetLicenceRefusals();
  assert.equal(licenceGate("adsbfi", "viewport", env()), true);
  assert.equal(licenceGate("adsblol", "viewport", env({ BILLING_ENABLED: "true" })), true);
  assert.deepEqual(licenceRefusals(), {});
  assert.equal(licenceGate("adsbfi", "viewport", env({ BILLING_ENABLED: "true" })), false);
  assert.equal(licenceGate("adsbfi", "viewport", env({ BILLING_ENABLED: "true" }), 7), false);
  assert.equal(licenceGate("adsbfi", "gapfill", env({ AIRCRAFT_MODE: "commercial" })), false);
  assert.equal(licenceGate("airplaneslive", "viewport", env({ AIRCRAFT_MODE: "commercial" })), false);
  assert.deepEqual(licenceRefusals(), { adsbfi: { viewport: 8, gapfill: 1 }, airplaneslive: { viewport: 1 } });
  resetLicenceRefusals();
  assert.deepEqual(licenceRefusals(), {});
});

test("snapshot reader: read at most every 30 s, null when none is registered or the read fails", () => {
  setAircraftSourceReader(null);
  assert.equal(aircraftRowsBySource(T0), null);
  let reads = 0;
  const reader = () => { reads++; return { adsbfi: 10 * reads }; };
  setAircraftSourceReader(reader);
  assert.deepEqual(aircraftRowsBySource(T0), { adsbfi: 10 });
  assert.deepEqual(aircraftRowsBySource(T0 + SOURCE_READ_CACHE_MS - 1), { adsbfi: 10 }, "cached");
  assert.deepEqual(aircraftRowsBySource(T0 + SOURCE_READ_CACHE_MS), { adsbfi: 20 });
  assert.equal(reads, 2);
  clearAircraftSourceReader(() => ({})); // not the registered one: no effect
  assert.deepEqual(aircraftRowsBySource(T0 + SOURCE_READ_CACHE_MS + 1), { adsbfi: 20 });
  clearAircraftSourceReader(reader);
  assert.equal(aircraftRowsBySource(T0), null);
  setAircraftSourceReader(() => { throw new Error("snapshot gone"); });
  assert.equal(aircraftRowsBySource(T0), null);
  setAircraftSourceReader(null);
});

// ── the readout: what commercial mode costs ──

test("readout: production's snapshot of 2026-12-06 would lose 100% and 90.6% of its aircraft in commercial mode", () => {
  // 20:39Z: 9,764 rows, all adsb.fi. 20:42Z: 5,535 rows, 5,012 adsb.fi and 523 adsb.lol (its LADD scope).
  const a = commercialModeReadout({ adsbfi: 9764 }, env());
  assert.equal(a.in_force, false);
  assert.equal(a.snapshot_rows, 9764);
  assert.equal(a.rows_from_not_asked, 9764);
  assert.equal(a.share_from_not_asked, 1);
  assert.equal(a.statement, "In commercial mode 9764 of the 9764 aircraft now in the worldwide snapshot (100%) would not be shown: they come from adsbfi, which commercial mode does not ask.");
  const b = commercialModeReadout({ adsbfi: 5012, adsblol: 523 }, env());
  assert.equal(b.rows_from_not_asked, 5012);
  assert.equal(Math.round(b.share_from_not_asked! * 1000) / 10, 90.6);
  assert.match(b.statement, /^In commercial mode 5012 of the 5535 aircraft now in the worldwide snapshot \(90\.6%\) would not be shown/);
  assert.deepEqual(b.not_asked.map((p) => p.key), ["airplaneslive", "adsbfi", "opensky", "adsbexchange"]);
  assert.deepEqual(b.rows_by_source, { adsbfi: 5012, adsblol: 523 });
});

test("readout: in force, empty and unread snapshots are each said as they are; an unknown provider's rows count as lost", () => {
  const on = commercialModeReadout({ adsblol: 523 }, env({ BILLING_ENABLED: "true" }));
  assert.equal(on.in_force, true);
  assert.equal(on.rows_from_not_asked, 0);
  assert.equal(on.statement, "Commercial mode is in force: airplaneslive, adsbfi, opensky are not asked. The worldwide snapshot holds 523 aircraft, all from cleared providers. What the providers that are off would add is not measured while they are off.");
  // rows from before the switch are still there for up to 10 minutes: counted, not hidden
  const aging = commercialModeReadout({ adsblol: 523, adsbfi: 40 }, env({ AIRCRAFT_MODE: "commercial" }));
  assert.equal(aging.rows_from_not_asked, 40);
  assert.match(aging.statement, /holds 563 aircraft, 40 of them still from those providers \(rows age out within 10 min\)/);
  const empty = commercialModeReadout({}, env());
  assert.equal(empty.snapshot_rows, 0);
  assert.equal(empty.share_from_not_asked, null, "no share is invented for an empty snapshot");
  assert.match(empty.statement, /empty right now, so the loss is not counted/);
  const unread = commercialModeReadout(null, env());
  assert.equal(unread.snapshot_rows, null);
  assert.equal(unread.rows_from_not_asked, null);
  assert.match(unread.statement, /could not be read, so the loss is not counted/);
  assert.match(commercialModeReadout(null, env({ BILLING_ENABLED: "true" })).statement, /Commercial mode is in force.*could not be read/);
  const odd = commercialModeReadout({ adsblol: 1, mystery: 3 }, env());
  assert.equal(odd.rows_from_not_asked, 3);
});

// ── the health block ──

test("health, non-commercial mode: the legacy providers are asked, and the block says what commercial mode would cost", () => {
  resetLicenceRefusals();
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const out = aircraftProvidersHealth(T0, env(), { adsblol: g }, AIRCRAFT_PROVIDERS, { adsbfi: 5012, adsblol: 523 });
  assert.equal(out.status, "ok");
  assert.deepEqual(out.legacy_uncleared, ["airplaneslive", "adsbfi"]);
  const row = (k: string) => out.disabled.find((d) => d.key === k)!;
  assert.deepEqual([row("adsbfi").legacy_path_active, row("adsbfi").asked_now, row("adsbfi").not_asked_reason], [true, true, null]);
  assert.deepEqual([row("opensky").legacy_path_active, row("opensky").asked_now], [false, false], "no credentials: not in the data path");
  assert.equal(out.commercial_mode.in_force, false);
  assert.equal(out.commercial_mode.rows_from_not_asked, 5012);
  assert.match(out.commercial_mode.statement, /5012 of the 5535 aircraft .* \(90\.6%\) would not be shown/);
  assert.deepEqual(out.commercial_mode.requests_not_sent, {});
});

test("health, commercial mode: no uncleared provider is asked, each says why, and the requests not sent are shown", () => {
  for (const e of COMMERCIAL) {
    resetLicenceRefusals();
    licenceGate("adsbfi", "viewport", env(e), 3);
    licenceGate("adsbfi", "gapfill", env(e));
    const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
    const out = aircraftProvidersHealth(T0, env({ ...e, OPENSKY_CLIENT_ID: "id", OPENSKY_CLIENT_SECRET: "s" }), { adsblol: g }, AIRCRAFT_PROVIDERS, { adsblol: 523 });
    assert.deepEqual(out.enabled, ["adsblol"]);
    assert.deepEqual(out.legacy_uncleared, [], JSON.stringify(e));
    for (const k of ["airplaneslive", "adsbfi", "opensky"]) {
      const d = out.disabled.find((x) => x.key === k)!;
      assert.equal(d.legacy_path_active, true, `${k}: a path names it`);
      assert.equal(d.asked_now, false, `${k}: and may not ask it`);
      assert.match(d.not_asked_reason!, k === "opensky" ? /not asked in either mode/ : /not asked in commercial mode/);
    }
    assert.equal(out.commercial_mode.in_force, true);
    assert.deepEqual(out.commercial_mode.requests_not_sent, { adsbfi: { viewport: 3, gapfill: 1 } });
    assert.equal(out.gates_top_level_status, false);
    // the only warning left is the setting contradicting billing
    const conflict = e.STRIPE_SECRET_KEY && e.AIRCRAFT_MODE === "noncommercial";
    assert.equal(out.status, conflict ? "warning" : "ok", JSON.stringify(e));
    assert.ok(!/does not yet switch off/.test(out.detail ?? ""), "the mode binds now: the old caveat is gone");
  }
  resetLicenceRefusals();
});

test("health, non-commercial mode with OpenSky credentials: it is named, not asked, and the row says why", () => {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const out = aircraftProvidersHealth(T0, env({ OPENSKY_CLIENT_ID: "id", OPENSKY_CLIENT_SECRET: "s" }), { adsblol: g }, AIRCRAFT_PROVIDERS, null);
  assert.equal(out.status, "ok");
  const os = out.disabled.find((d) => d.key === "opensky")!;
  assert.deepEqual([os.legacy_path_active, os.asked_now], [true, false]);
  assert.match(os.not_asked_reason!, /not asked in either mode until the licence is held/);
  assert.deepEqual(out.legacy_uncleared, ["airplaneslive", "adsbfi"], "OpenSky is not among the providers asked");
  assert.equal(out.commercial_mode.snapshot_rows, null);
});

test("health: with no snapshot registered the live call still answers, and claims no count", () => {
  setAircraftSourceReader(null);
  const live = aircraftProvidersHealth();
  assert.equal(live.commercial_mode.snapshot_rows, null);
  assert.equal(live.commercial_mode.share_from_not_asked, null);
  // globalAircraft.ts registers the reader at boot and unregisters it on stop
  const glob = fs.readFileSync(path.join(HERE, "globalAircraft.ts"), "utf8");
  assert.ok(glob.includes("setAircraftSourceReader(sourceReader);"));
  assert.ok(glob.includes("clearAircraftSourceReader(sourceReader);"));
  assert.ok(glob.includes("...commercialModeReadout(summary.rows_by_source, env),"), "the worldwide endpoint's coverage block carries the same readout");
});
