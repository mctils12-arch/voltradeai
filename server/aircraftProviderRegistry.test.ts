// The aircraft provider registry (server/providers/aircraft/*, 2026-12-06).
//
// What these tests hold:
//   1. the registry's adsb.lol numbers equal the constants adsbGovernor.ts
//      held before it read them from the registry (behaviour identical);
//   2. exactly one provider is enabled, under every mode and billing signal;
//   3. a non-commercial provider can never be enabled while billing signals
//      are present (the same billingActive the MONETIZATION TRIPWIRE uses);
//   4. AIRCRAFT_MODE is a declared switch that today changes nothing;
//   5. "disabled in the registry" can never hide a provider that a legacy
//      path still calls: the registry and providerCompliance.ts agree;
//   6. the /api/health block: used vs ceiling per minute and per day for the
//      enabled provider, wired into the handler, never a gate.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  ADSB_LOL_UA, DEFAULT_ADSB_TOTAL_RPS_CEILING, DEFAULT_GLOBAL_SWEEP_RPS, DISC_LANE_MIN_DAILY, GOVERNED_PROVIDER_KEY,
  QUOTA_FULL_MIN_DAILY, SCOPES_QUOTA_SHARE, SWEEP_QUOTA_SHARE, TRACKED_QUOTA_SHARE, TRACKED_QUOTA_SHARE_FULL,
  UpstreamGovernor, adsbLolKeyHeader, adsbLolRequestHeaders, governorForProvider, governorFromEnv,
} from "./adsbGovernor";
import {
  ADSB_LOL, AIRCRAFT_PROVIDERS, aircraftMode, aircraftProvider, declaredTier, enableDecision, enabledAircraftProviders,
  legacyActive, legacyUnclearedProviders, tiersForDailyLimit, tripwireProviders, type AircraftProviderSpec,
} from "./providers/aircraft/index";
import { aircraftProvidersHealth } from "./providers/aircraft/health";
import { CREDENTIAL_GATED_NON_COMMERCIAL_PROVIDERS, NON_COMMERCIAL_AIRCRAFT_PROVIDERS, billingActive } from "./providerCompliance";
import { SERVING_CHECKS } from "./healthGate";
import { discUrl, typeUrl } from "./globalSweep";
import { scopeUrl } from "./globalScopes";
import { fastLaneUrl } from "./aircraftFastLane";
import { batchUrl, hexBatchUrl } from "./trackedPlanes";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 6, 12, 0, 0);
const DAY = 86_400_000;
const env = (o: Record<string, string> = {}) => o as NodeJS.ProcessEnv;
/** a response-headers stand-in */
const headers = (h: Record<string, string>) => ({ get: (n: string) => h[n.toLowerCase()] ?? null });

/** every combination of the mode setting and the billing signals */
const ENVS: Record<string, string>[] = [];
for (const mode of [undefined, "noncommercial", "commercial", "nonsense"]) {
  for (const billing of [{}, { BILLING_ENABLED: "true" }, { STRIPE_SECRET_KEY: "sk_test_x" }]) {
    for (const opensky of [{}, { OPENSKY_CLIENT_ID: "id", OPENSKY_CLIENT_SECRET: "s" }]) {
      ENVS.push({ ...(mode ? { AIRCRAFT_MODE: mode } : {}), ...billing, ...opensky });
    }
  }
}

// ── 1. behaviour identical: the registry's adsb.lol numbers are the previous constants ──

test("the registry's adsb.lol pacing equals the constants the governor held before 2026-12-06", () => {
  const p = ADSB_LOL.governor!;
  // the literals below are the values in adsbGovernor.ts at v1.0.1597
  assert.equal(p.quotaFullMinDaily, 5000);
  assert.equal(p.sweepQuotaShare, 0.6);
  assert.equal(p.trackedQuotaShare, 0.4);
  assert.equal(p.trackedQuotaShareFull, 0.25);
  assert.equal(p.scopesQuotaShare, 0.1);
  assert.equal(p.discLaneMinDaily, 20000);
  assert.equal(p.sweepRps, 0.4);
  assert.equal(p.totalRpsCeiling, 1.0);
  assert.equal(p.userAgent, "voltradeai-datacore/1.0 (+https://voltradeai.com)");
  assert.equal(p.keyEnv, "ADSBLOL_API_KEY");
  assert.equal(p.keyHeader, "x-api-key");
  assert.equal(ADSB_LOL.key, "adsblol");
});

test("the governor's exported constants are the registry's values (no second copy)", () => {
  const p = ADSB_LOL.governor!;
  assert.equal(QUOTA_FULL_MIN_DAILY, p.quotaFullMinDaily);
  assert.equal(SWEEP_QUOTA_SHARE, p.sweepQuotaShare);
  assert.equal(TRACKED_QUOTA_SHARE, p.trackedQuotaShare);
  assert.equal(TRACKED_QUOTA_SHARE_FULL, p.trackedQuotaShareFull);
  assert.equal(SCOPES_QUOTA_SHARE, p.scopesQuotaShare);
  assert.equal(DISC_LANE_MIN_DAILY, p.discLaneMinDaily);
  assert.equal(DEFAULT_GLOBAL_SWEEP_RPS, p.sweepRps);
  assert.equal(DEFAULT_ADSB_TOTAL_RPS_CEILING, p.totalRpsCeiling);
  assert.equal(ADSB_LOL_UA, p.userAgent);
  assert.equal(GOVERNED_PROVIDER_KEY, ADSB_LOL.key);
  // the source holds no literal of its own any more
  const src = fs.readFileSync(path.join(HERE, "adsbGovernor.ts"), "utf8");
  for (const name of ["QUOTA_FULL_MIN_DAILY", "SWEEP_QUOTA_SHARE", "TRACKED_QUOTA_SHARE", "TRACKED_QUOTA_SHARE_FULL",
    "SCOPES_QUOTA_SHARE", "DISC_LANE_MIN_DAILY", "DEFAULT_GLOBAL_SWEEP_RPS", "DEFAULT_ADSB_TOTAL_RPS_CEILING"]) {
    assert.match(src, new RegExp(`export const ${name} = POLICY\\.`), `${name} must read the registry`);
  }
});

test("governorFromEnv is the registry provider's governor: same rates, same env overrides, same key reading", () => {
  const a = governorFromEnv(env());
  assert.equal(a.bgRps, 0.4);
  assert.equal(a.ceilingRps, 1.0);
  assert.equal(governorFromEnv(env({ GLOBAL_SWEEP_RPS: "0.1", ADSB_TOTAL_RPS_CEILING: "2" })).bgRps, 0.1);
  assert.equal(governorFromEnv(env({ GLOBAL_SWEEP_RPS: "0.1", ADSB_TOTAL_RPS_CEILING: "2" })).ceilingRps, 2);
  assert.equal(governorFromEnv(env({ ADSBLOL_API_KEY: "k" })).stats(T0).quota.key_configured, true);
  assert.equal(governorFromEnv(env({ ADSBLOL_API_KEY: "   " })).stats(T0).quota.key_configured, false);
  assert.deepEqual(adsbLolKeyHeader(env({ ADSBLOL_API_KEY: " k1 " })), { "x-api-key": "k1" });
  assert.deepEqual(adsbLolKeyHeader(env()), {});
  assert.deepEqual(adsbLolRequestHeaders(env()), { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" });
  // a provider that declares no pacing cannot be governed by accident
  const fi = aircraftProvider("adsbfi")!;
  assert.throws(() => governorForProvider(fi, env()), /declares no governor policy/);
});

test("the mode and the billing signals change nothing in the governor", () => {
  const base = governorFromEnv(env()).stats(T0);
  for (const e of ENVS) assert.deepEqual(governorFromEnv(env(e)).stats(T0), base, JSON.stringify(e));
});

test("adsb.lol's declared endpoints are the URLs the feed modules build today", () => {
  const e = ADSB_LOL.endpoints;
  assert.equal(e.disc!(40.123456, -74.5, 250), discUrl({ lat: 40.123456, lon: -74.5, radiusNm: 250 }));
  assert.equal(e.type!(["B738", "A320"]), typeUrl(["B738", "A320"]));
  for (const s of ["mil", "ladd", "pia"] as const) assert.equal(e.scope!(s), scopeUrl(s));
  assert.equal(e.hex!(["a1b2c3"]), fastLaneUrl("a1b2c3"));
  assert.equal(e.hex!(["a1b2c3", "d4e5f6"]), hexBatchUrl(["a1b2c3", "d4e5f6"]));
  assert.equal(e.reg!(["N123AB", "G-KELS"]), batchUrl(["N123AB", "G-KELS"]));
  // ... and the viewport chain's own adsb.lol entry (aircraftViewportRoute.ts) is the same disc shape
  const routes = fs.readFileSync(path.join(HERE, "aircraftViewportRoute.ts"), "utf8");
  assert.ok(routes.includes("`https://api.adsb.lol/v2/point/${la.toFixed(3)}/${lo.toFixed(3)}/${r}`"));
});

test("adsb.lol's published tiers: the three free figures the governor's header reading meets, and the paid ladder", () => {
  const perDay = (name: string) => ADSB_LOL.tiers.find((t) => t.name === name)!.ceilings.perDay;
  assert.equal(perDay("anonymous"), 500);
  assert.equal(perDay("adhoc"), 1_000);
  assert.equal(perDay("feeder"), 7_200);
  assert.deepEqual(tiersForDailyLimit(ADSB_LOL, 500).map((t) => t.name), ["anonymous"]);
  assert.deepEqual(tiersForDailyLimit(ADSB_LOL, 7_200).map((t) => t.name), ["feeder", "tower"], "two plans share 7,200 a day");
  assert.deepEqual(tiersForDailyLimit(ADSB_LOL, 123), []);
  assert.deepEqual(tiersForDailyLimit(ADSB_LOL, null), []);
  // the monthly allowance of a keyed tier is far under 30 x its daily figure: declared, so nobody plans on the daily one alone
  const feeder = ADSB_LOL.tiers.find((t) => t.name === "feeder")!;
  assert.equal(feeder.ceilings.perMonth, 72_000);
  assert.ok(feeder.ceilings.perMonth! < 30 * feeder.ceilings.perDay!);
  assert.equal(ADSB_LOL.maxRadiusNm, 250);
  assert.equal(ADSB_LOL.licence.class, "commercial");
  assert.equal(ADSB_LOL.licence.name, "ODbL 1.0");
});

// ── 2. the registry is well-formed, and exactly one provider is enabled ──

test("every provider declares ceilings, radius, endpoints, licence, coverage and where it was verified", () => {
  const keys = AIRCRAFT_PROVIDERS.map((p) => p.key);
  assert.deepEqual(keys, ["adsblol", "airplaneslive", "adsbfi", "opensky", "flyitalyadsb", "usreports", "adsbexchange"]);
  assert.equal(new Set(keys).size, keys.length, "keys are unique");
  for (const p of AIRCRAFT_PROVIDERS) {
    assert.match(p.key, /^[a-z0-9]+$/, p.key);
    assert.ok(p.label && p.homepage.startsWith("https://") && p.docsUrl.startsWith("https://"), p.key);
    assert.ok(["commercial", "non-commercial", "licensed"].includes(p.licence.class), `${p.key}: licence class`);
    assert.ok(p.licence.name && p.licence.summary && p.licence.termsUrl.startsWith("https://"), `${p.key}: licence text`);
    assert.equal(typeof p.licence.termsRead, "boolean");
    assert.ok(p.tiers.length >= 1, `${p.key}: at least one tier`);
    assert.ok(declaredTier(p), `${p.key}: its declared tier "${p.tier}" is one of its tiers`);
    assert.equal(new Set(p.tiers.map((t) => t.name)).size, p.tiers.length, `${p.key}: tier names are unique`);
    for (const t of p.tiers) {
      for (const k of ["perSecond", "perMinute", "perHour", "perDay"] as const) {
        const v = t.ceilings[k];
        assert.ok(v === null || (Number.isFinite(v) && v > 0), `${p.key}/${t.name}: ${k} is a positive number or null (never 0, never a guess)`);
      }
      assert.ok(t.price === null || t.price.length > 0);
      assert.ok(t.requires.length > 0);
    }
    assert.ok(p.maxRadiusNm === null || (p.maxRadiusNm > 0 && p.maxRadiusNm <= 300), `${p.key}: radius`);
    assert.ok(["measured", "provider statement", "not established"].includes(p.coverage.basis));
    if (p.coverage.basis === "not established") assert.deepEqual(p.coverage.good, [], `${p.key}: no region is listed on a guess`);
    else assert.ok(p.coverage.good.length > 0);
    assert.ok(p.coverage.note.length > 0);
    assert.match(p.verified.on, /^\d{4}-\d{2}-\d{2}$/);
    assert.ok(p.verified.sources.length >= 1, `${p.key}: where its numbers were read`);
    // a provider that is not ours to use commercially never claims a held licence
    if (p.licence.class === "licensed") assert.equal(p.licence.held, false, `${p.key}: no licence is held`);
    // only a governed provider carries pacing
    assert.equal(!!p.governor, p.enabled, `${p.key}: a governor policy exactly when enabled`);
  }
});

test("licence classes as recorded in the compliance register (research/wishlist.md)", () => {
  const cls = Object.fromEntries(AIRCRAFT_PROVIDERS.map((p) => [p.key, p.licence.class]));
  assert.deepEqual(cls, {
    adsblol: "commercial", airplaneslive: "non-commercial", adsbfi: "non-commercial",
    opensky: "licensed", flyitalyadsb: "commercial", usreports: "commercial", adsbexchange: "licensed",
  });
  const wish = fs.readFileSync(path.join(HERE, "..", "research", "wishlist.md"), "utf8");
  assert.ok(wish.includes("AIRCRAFT PROVIDER COMPLIANCE REGISTER"), "the register section is in wishlist.md");
  const start = wish.indexOf("AIRCRAFT PROVIDER COMPLIANCE REGISTER");
  const register = wish.slice(start, start + 12_000);
  const rows = register.split("\n").filter((l) => /^\| `[a-z0-9]+` \|/.test(l));
  assert.equal(rows.length, AIRCRAFT_PROVIDERS.length, "one register row per declared provider, and no row for an undeclared one");
  for (const p of AIRCRAFT_PROVIDERS) {
    const row = rows.find((l) => l.startsWith(`| \`${p.key}\` |`));
    assert.ok(row, `${p.key} has a row in the register`);
    assert.ok(row!.startsWith(`| \`${p.key}\` | ${p.licence.class} |`), `${p.key}: the register row states its class "${p.licence.class}"`);
    // the registry state column agrees with the code
    assert.ok(row!.includes(p.enabled ? "ENABLED" : "declared, DISABLED"), `${p.key}: enabled state in the register`);
  }
});

test("ONLY adsb.lol is enabled, whatever the mode, the billing signals or the OpenSky credentials", () => {
  assert.deepEqual(AIRCRAFT_PROVIDERS.filter((p) => p.enabled).map((p) => p.key), ["adsblol"]);
  for (const e of ENVS) {
    assert.deepEqual(enabledAircraftProviders(env(e)).map((p) => p.key), ["adsblol"], JSON.stringify(e));
  }
});

// ── 3. the licence rule ──

/** a registry in which EVERY provider has been switched on by hand */
const allOn: AircraftProviderSpec[] = AIRCRAFT_PROVIDERS.map((p) => ({ ...p, enabled: true }));

test("a non-commercial provider can never be enabled while billing signals are present", () => {
  const nonCommercial = allOn.filter((p) => p.licence.class === "non-commercial");
  assert.deepEqual(nonCommercial.map((p) => p.key), ["airplaneslive", "adsbfi"]);
  for (const billing of [{ BILLING_ENABLED: "true" }, { STRIPE_SECRET_KEY: "sk_test_x" }, { BILLING_ENABLED: "true", STRIPE_SECRET_KEY: "dummy" }]) {
    // ... whatever AIRCRAFT_MODE says: a setting cannot talk the rule down
    for (const mode of [undefined, "noncommercial", "commercial", "NONCOMMERCIAL", "off"]) {
      const e = env({ ...billing, ...(mode ? { AIRCRAFT_MODE: mode } : {}) });
      assert.equal(billingActive(e), true, "the tripwire's own billing test");
      for (const p of nonCommercial) {
        const d = enableDecision(p, e);
        assert.equal(d.enabled, false, `${p.key} under ${JSON.stringify(e)}`);
        assert.match(d.reason, /billing signals/);
      }
      const on = enabledAircraftProviders(e, allOn).map((p) => p.key);
      // CHANGED ASSERTION 2026-12-27: FlyItalyADSB joins adsb.lol: its terms, read that day, allow commercial use
      assert.deepEqual(on, ["adsblol", "flyitalyadsb", "usreports"], `with everything switched on, billing leaves only the cleared providers (${JSON.stringify(e)})`);
    }
  }
});

test("the same provider runs with no billing signal in non-commercial mode, and stops in commercial mode", () => {
  const fi = allOn.find((p) => p.key === "adsbfi")!;
  assert.equal(enableDecision(fi, env()).enabled, true);
  assert.equal(enableDecision(fi, env({ AIRCRAFT_MODE: "noncommercial" })).enabled, true);
  const d = enableDecision(fi, env({ AIRCRAFT_MODE: "commercial" }));
  assert.equal(d.enabled, false);
  assert.match(d.reason, /commercial mode/);
  assert.deepEqual(enabledAircraftProviders(env({ AIRCRAFT_MODE: "commercial" }), allOn).map((p) => p.key), ["adsblol", "flyitalyadsb", "usreports"]);
  assert.deepEqual(
    enabledAircraftProviders(env(), allOn).map((p) => p.key),
    ["adsblol", "airplaneslive", "adsbfi", "flyitalyadsb", "usreports"],
    "non-commercial mode: everything except the two that need a licence we do not hold",
  );
});

test("a licensed provider never runs until the licence is held, in either mode", () => {
  for (const key of ["opensky", "adsbexchange"]) {
    const p = allOn.find((x) => x.key === key)!;
    for (const e of ENVS) {
      const d = enableDecision(p, env(e));
      assert.equal(d.enabled, false, `${key} ${JSON.stringify(e)}`);
      assert.match(d.reason, /licence we do not hold/);
    }
    const held = { ...p, licence: { ...p.licence, held: true } };
    assert.equal(enableDecision(held, env({ BILLING_ENABLED: "true" })).enabled, true, "a held licence runs under billing");
  }
});

test("a commercial claim that was not read in the provider's own terms does not count under billing", () => {
  // CHANGED ASSERTION 2026-12-27: FlyItalyADSB's terms have now been read (termsRead true), so the unread case is
  // built here from its spec; the rule itself is unchanged
  const read = allOn.find((p) => p.key === "flyitalyadsb")!;
  assert.equal(read.licence.termsRead, true);
  assert.equal(read.licence.termsUrl, "https://flyitalyadsb.com/terms/");
  const fly = { ...read, licence: { ...read.licence, termsRead: false } };
  assert.equal(enableDecision(fly, env()).enabled, true);
  for (const e of [{ BILLING_ENABLED: "true" }, { STRIPE_SECRET_KEY: "x" }, { AIRCRAFT_MODE: "commercial" }]) {
    const d = enableDecision(fly, env(e));
    assert.equal(d.enabled, false, JSON.stringify(e));
    assert.match(d.reason, /not read in the provider's own terms/);
  }
  assert.equal(enableDecision({ ...fly, licence: { ...fly.licence, termsRead: true } }, env({ BILLING_ENABLED: "true" })).enabled, true);
  // adsb.lol's class WAS read in its terms: it runs everywhere
  assert.equal(ADSB_LOL.licence.termsRead, true);
});

test("the declared flag comes first: a provider that is not enabled is off under every env", () => {
  for (const p of AIRCRAFT_PROVIDERS.filter((x) => !x.enabled)) {
    for (const e of ENVS) {
      const d = enableDecision(p, env(e));
      assert.equal(d.enabled, false);
      assert.equal(d.reason, "declared in the registry, not enabled");
    }
  }
});

// ── 4. AIRCRAFT_MODE ──

test("AIRCRAFT_MODE: two values, default non-commercial, billing forces commercial", () => {
  assert.deepEqual(aircraftMode(env()), { mode: "noncommercial", source: "default", requested: null, conflict: false });
  assert.deepEqual(aircraftMode(env({ AIRCRAFT_MODE: "commercial" })), { mode: "commercial", source: "env", requested: "commercial", conflict: false });
  assert.deepEqual(aircraftMode(env({ AIRCRAFT_MODE: " NonCommercial " })), { mode: "noncommercial", source: "env", requested: "noncommercial", conflict: false });
  assert.deepEqual(aircraftMode(env({ AIRCRAFT_MODE: "free" })), { mode: "noncommercial", source: "default", requested: null, conflict: false }, "an unknown value is not a mode");
  assert.deepEqual(aircraftMode(env({ BILLING_ENABLED: "true" })), { mode: "commercial", source: "billing", requested: null, conflict: false });
  assert.deepEqual(
    aircraftMode(env({ STRIPE_SECRET_KEY: "sk", AIRCRAFT_MODE: "noncommercial" })),
    { mode: "commercial", source: "billing", requested: "noncommercial", conflict: true },
    "the setting can make the chain stricter, never looser",
  );
});

test("AIRCRAFT_MODE changes nothing in the ENABLED set or the enabled provider's figures; it binds the legacy paths", () => {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  g.noteQuota(headers({ "x-ratelimit-limit": "500, 500;w=86400", "x-ratelimit-remaining": "239", "x-ratelimit-reset": "3600" }), T0, 200);
  const a = aircraftProvidersHealth(T0, env({ AIRCRAFT_MODE: "noncommercial" }), { adsblol: g });
  const b = aircraftProvidersHealth(T0, env({ AIRCRAFT_MODE: "commercial" }), { adsblol: g });
  assert.deepEqual(a.enabled, ["adsblol"]);
  assert.deepEqual(b.enabled, a.enabled);
  assert.deepEqual(b.providers, a.providers);
  assert.equal(a.mode, "noncommercial");
  assert.equal(b.mode, "commercial");
  // since the mode binds (aircraftLicenceGate.test.ts), commercial mode asks no
  // uncleared provider and there is nothing left to warn about
  assert.equal(a.status, "ok");
  assert.equal(b.status, "ok");
  assert.deepEqual(a.legacy_uncleared, ["airplaneslive", "adsbfi"]);
  assert.deepEqual(b.legacy_uncleared, []);
  assert.equal(b.commercial_mode.in_force, true);
});

// ── 5. the registry and the compliance tripwire agree ──

test("every provider a legacy path still calls is declared so, and the tripwire counts exactly those", () => {
  for (const e of ENVS) {
    assert.deepEqual(
      [...legacyUnclearedProviders(env(e))].sort(), [...tripwireProviders(env(e))].sort(),
      `registry legacy list == providerCompliance's active list under ${JSON.stringify(e)}`,
    );
  }
  // the static list and the credential-gated list, one by one
  for (const key of NON_COMMERCIAL_AIRCRAFT_PROVIDERS) {
    const p = aircraftProvider(key)!;
    assert.ok(p, `${key} is in the registry`);
    assert.notEqual(p.licence.class, "commercial");
    assert.deepEqual(p.legacy!.gatedByEnv, [], `${key}: always in the data path`);
    assert.equal(p.enabled, false);
  }
  for (const g of CREDENTIAL_GATED_NON_COMMERCIAL_PROVIDERS) {
    const p = aircraftProvider(g.key)!;
    assert.notEqual(p.licence.class, "commercial");
    assert.deepEqual(p.legacy!.gatedByEnv, g.envAll, `${g.key}: same credentials gate it`);
    assert.equal(legacyActive(p, env()), false);
    assert.equal(legacyActive(p, env(Object.fromEntries(g.envAll.map((k) => [k, "x"])))), true);
  }
  // a provider nothing calls says so
  assert.equal(aircraftProvider("adsbexchange")!.legacy, null);
  // CHANGED ASSERTION 2026-12-27: FlyItalyADSB is called by the sweep failover, only while its key is set
  const fly = aircraftProvider("flyitalyadsb")!;
  assert.deepEqual(fly.legacy!.gatedByEnv, ["FLYITALYADSB_API_KEY"]);
  assert.equal(fly.enabled, false);
  assert.equal(legacyActive(fly, env()), false, "no key: not in the data path");
  assert.equal(legacyActive(fly, env({ FLYITALYADSB_API_KEY: "x" })), true);
  assert.deepEqual(legacyUnclearedProviders(env({ FLYITALYADSB_API_KEY: "x" })), ["airplaneslive", "adsbfi"], "it is cleared: the tripwire's list does not grow");
  assert.equal(ADSB_LOL.legacy, null, "adsb.lol is governed, not legacy");
});

test("each declared legacy path is a module that really names the provider's host", () => {
  const hosts: Record<string, RegExp> = {
    airplaneslive: /api\.airplanes\.live/, adsbfi: /opendata\.adsb\.fi|adsbFiDiscUrl|adsbFiHexUrl|gapFiller/, opensky: /opensky-network\.org/,
    flyitalyadsb: /FLYITALY_ADSB\.endpoints\.disc/, // its host is written only in the registry entry
  };
  for (const p of AIRCRAFT_PROVIDERS) {
    if (!p.legacy) continue;
    assert.ok(p.legacy.paths.length >= 1);
    for (const entry of p.legacy.paths) {
      const file = entry.split(" ")[0];
      const src = fs.readFileSync(path.join(HERE, "..", file), "utf8");
      assert.match(src, hosts[p.key], `${file} is declared as a legacy caller of ${p.key}`);
    }
  }
});

test("no new provider is called: the registry folder fetches nothing and reads no secret", () => {
  const dir = path.join(HERE, "providers", "aircraft");
  const files = fs.readdirSync(dir).filter((f) => f.endsWith(".ts"));
  assert.deepEqual(files.sort(), ["adsbexchange.ts", "adsbfi.ts", "adsblol.ts", "airplaneslive.ts", "budget.ts", "flyitalyadsb.ts", "health.ts", "index.ts", "licenceGate.ts", "opensky.ts", "providerEvents.ts", "types.ts", "usreports.ts"]);
  for (const f of files) {
    const src = fs.readFileSync(path.join(dir, f), "utf8");
    assert.doesNotMatch(src, /\bfetch\s*\(/, `${f} sends no request`);
    assert.doesNotMatch(src, /process\.env\.[A-Z_]*(KEY|SECRET|TOKEN)/, `${f} reads no secret`);
    // the registry is map/data-side code: nothing from the trading bot
    assert.doesNotMatch(src, /from "\.\.\/\.\.\/(bot|billing|auth)"/, `${f} imports no bot, billing or auth code`);
  }
  // the hosts of FlyItalyADSB and ADS-B Exchange are named nowhere else in the server (the one FlyItalyADSB
  // caller, flyItalyFeed.ts, takes its URL from the registry entry)
  for (const f of fs.readdirSync(HERE).filter((x) => x.endsWith(".ts") && !x.endsWith(".test.ts"))) {
    const src = fs.readFileSync(path.join(HERE, f), "utf8");
    assert.doesNotMatch(src, /flyitalyadsb\.com|adsbexchange\.com|rapidapi\.com/i, `${f} must not call a provider that is only declared`);
  }
});

// ── 6. the /api/health block ──

test("health: used vs ceiling per minute and per day for the enabled provider", () => {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  // three responses in the last minute, one older; adsb.lol's headers state 500 a day, 239 left
  const h = (remaining: number) => headers({ "x-ratelimit-limit": "500, 500;w=86400", "x-ratelimit-remaining": String(remaining), "x-ratelimit-reset": "12000" });
  g.noteQuota(h(242), T0 - 90_000, 200);
  g.noteQuota(h(241), T0 - 40_000, 200);
  g.noteQuota(h(240), T0 - 20_000, 200);
  g.noteQuota(h(239), T0 - 1_000, 200);
  const out = aircraftProvidersHealth(T0, env(), { adsblol: g });
  assert.equal(out.status, "ok");
  assert.equal(out.gates_top_level_status, false);
  assert.equal(out.mode, "noncommercial");
  assert.deepEqual(out.enabled, ["adsblol"]);
  assert.deepEqual(Object.keys(out.providers), ["adsblol"], "the per-provider block is for the enabled provider only");
  const p = out.providers.adsblol;
  assert.equal(p.licence_class, "commercial");
  assert.equal(p.licence, "ODbL 1.0");
  assert.deepEqual(p.tier, ["anonymous"]);
  assert.equal(p.tier_basis, "the provider's response headers");
  assert.equal(p.key_configured, false);
  assert.equal(p.quota_mode, "watched_only");
  assert.deepEqual(p.per_minute, {
    used: 3, ceiling: 60,
    ceiling_basis: "our own ceiling (60 a minute); the provider publishes no per-minute figure for this tier",
    provider_ceiling: null, our_ceiling: 60,
  });
  assert.deepEqual(p.per_day, {
    used: 261, ceiling: 500, remaining: 239, answered_to_this_process: 4,
    utc_day: "2026-12-06", reset_at: T0 - 1_000 + 12_000_000, exhausted: false,
  });
  // every declared provider is accounted for: enabled or listed as disabled with its reason
  assert.deepEqual(out.disabled.map((d) => d.key), ["airplaneslive", "adsbfi", "opensky", "flyitalyadsb", "usreports", "adsbexchange"]);
  assert.deepEqual(out.disabled.filter((d) => d.legacy_path_active).map((d) => d.key), ["airplaneslive", "adsbfi"]);
  assert.deepEqual(out.legacy_uncleared, ["airplaneslive", "adsbfi"]);
  for (const d of out.disabled) assert.equal(d.reason, "declared in the registry, not enabled");
});

test("health: a keyed tier shows the provider's published per-minute figure next to ours; a spent quota reads exhausted", () => {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 5, keyConfigured: true });
  g.noteQuota(headers({ "x-ratelimit-limit": "7200", "x-ratelimit-remaining": "7000" }), T0, 200);
  const p = aircraftProvidersHealth(T0, env(), { adsblol: g }).providers.adsblol;
  assert.deepEqual(p.tier, ["feeder", "tower"]);
  assert.equal(p.key_configured, true);
  assert.equal(p.quota_mode, "full");
  assert.equal(p.per_minute.provider_ceiling, 144);
  assert.equal(p.per_minute.our_ceiling, 300);
  assert.equal(p.per_minute.ceiling, 144, "the lower of the two is the ceiling in force");
  assert.match(p.per_minute.ceiling_basis, /publishes 144 a minute/);
  assert.equal(p.per_day.used, 200);
  // ours under theirs
  const g2 = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  g2.noteQuota(headers({ "x-ratelimit-limit": "7200", "x-ratelimit-remaining": "7000" }), T0, 200);
  const p2 = aircraftProvidersHealth(T0, env(), { adsblol: g2 }).providers.adsblol;
  assert.equal(p2.per_minute.ceiling, 60);
  assert.match(p2.per_minute.ceiling_basis, /our own ceiling \(60 a minute\), under the provider's published 144/);
  // the quota's own 429
  const g3 = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  g3.noteQuota(headers({ "x-ratelimit-limit": "500", "x-ratelimit-remaining": "0", "x-ratelimit-reset": "600", "x-envoy-ratelimited": "true" }), T0, 429);
  const p3 = aircraftProvidersHealth(T0 + 1, env(), { adsblol: g3 }).providers.adsblol;
  assert.equal(p3.per_day.exhausted, true);
  assert.equal(p3.per_day.used, 500);
  assert.equal(p3.per_day.remaining, 0);
});

test("health: before any response nothing is claimed; the day count starts again at 00:00 UTC; the minute window is bounded", () => {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const cold = aircraftProvidersHealth(T0, env(), { adsblol: g }).providers.adsblol;
  assert.equal(cold.per_day.used, null);
  assert.equal(cold.per_day.ceiling, null);
  assert.equal(cold.per_day.remaining, null);
  assert.equal(cold.per_day.answered_to_this_process, 0);
  assert.equal(cold.per_minute.used, 0);
  assert.deepEqual(cold.tier, ["anonymous"]);
  assert.equal(cold.tier_basis, "declared (no response has stated a limit yet)");
  assert.equal(cold.quota_mode, "unknown");
  // a response with no headers at all is still a response
  g.noteQuota(null, T0, 200);
  g.noteQuota(undefined, T0 + 1, 200);
  assert.equal(g.usage(T0 + 2).day.answered_to_this_process, 2);
  assert.equal(g.usage(T0 + 2).minute.used, 2);
  // the next UTC day starts from 0 (and the minute window has aged out)
  const nextDay = (Math.floor(T0 / DAY) + 1) * DAY + 5_000;
  assert.equal(g.usage(nextDay).day.answered_to_this_process, 0);
  assert.equal(g.usage(nextDay).day.utc_day, "2026-12-07");
  assert.equal(g.usage(nextDay).minute.used, 0);
  g.noteQuota(null, nextDay, 200);
  assert.equal(g.usage(nextDay).day.answered_to_this_process, 1);
  // a storm of responses cannot grow the list without bound
  for (let i = 0; i < 6_000; i++) g.noteQuota(null, nextDay + 10, 200);
  assert.ok(g.usage(nextDay + 10).minute.used <= 5_000);
  assert.equal(g.usage(nextDay + 10).day.answered_to_this_process, 6_001);
});

test("health: counting responses changed no decision the governor makes", () => {
  // the same sequence with and without the counters being read
  const mk = () => new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const a = mk(); const b = mk();
  const hdr = headers({ "x-ratelimit-limit": "500", "x-ratelimit-remaining": "10", "x-ratelimit-reset": "100" });
  for (const g of [a, b]) {
    assert.equal(g.noteQuota(hdr, T0, 200), false);
    assert.equal(g.tryAcquireBackground(T0), false, "watched_only: the sweep does not ask");
    assert.equal(g.laneAllowed("tracked", T0), true);
    assert.equal(g.laneAllowed("viewport", T0), false);
  }
  b.usage(T0); b.usage(T0 + 30_000);
  assert.deepEqual(a.stats(T0 + 60_000), b.stats(T0 + 60_000));
});

test("health: an enabled provider with no governor is reported, not left out", () => {
  const out = aircraftProvidersHealth(T0, env(), {});
  assert.equal(out.status, "warning");
  assert.match(out.detail!, /adsblol is enabled but has no governor/);
  assert.deepEqual(out.enabled, ["adsblol"]);
});

test("health: billing with a mode that asks for non-commercial says so; the block never names a secret", () => {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1, keyConfigured: true });
  const out = aircraftProvidersHealth(T0, env({ STRIPE_SECRET_KEY: "dummy-SECRETVALUE", AIRCRAFT_MODE: "noncommercial", ADSBLOL_API_KEY: "KEYVALUE" }), { adsblol: g });
  assert.equal(out.mode, "commercial");
  assert.equal(out.mode_source, "billing");
  assert.equal(out.mode_conflict, true);
  assert.equal(out.status, "warning");
  assert.match(out.detail!, /AIRCRAFT_MODE=noncommercial is set while billing signals are present/);
  const text = JSON.stringify(out);
  assert.ok(!text.includes("SECRETVALUE") && !text.includes("KEYVALUE"));
});

test("health: the block is wired into /api/health and is not a deploy gate", () => {
  const bot = fs.readFileSync(path.join(HERE, "bot.ts"), "utf8");
  const start = bot.indexOf('app.get("/api/health"');
  assert.ok(start > 0, "health handler not found");
  const end = bot.indexOf("app.get(", start + 10);
  const handler = bot.slice(start, end > 0 ? end : undefined);
  assert.ok(handler.includes("checks.checks.aircraft_providers = aircraftProvidersHealth();"), "the handler carries the block");
  assert.match(handler, /checks\.checks\.aircraft_providers = \{ status: "unknown"[^}]*gates_top_level_status: false \}/, "a failure to evaluate is reported, not thrown");
  assert.ok(!(SERVING_CHECKS as readonly string[]).includes("aircraft_providers"), "it must never gate a deploy");
  // the block itself never sets the top-level status: only its own
  const block = handler.slice(handler.indexOf("Check 5f"), handler.indexOf("Check 6:"));
  assert.doesNotMatch(block, /checks\.status\s*=/);
  // the live singleton answers without a request having been made
  const live = aircraftProvidersHealth();
  assert.deepEqual(live.enabled, ["adsblol"]);
  assert.equal(live.gates_top_level_status, false);
});
