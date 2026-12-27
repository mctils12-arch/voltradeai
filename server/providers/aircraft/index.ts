// THE AIRCRAFT PROVIDER REGISTRY (GridVision overhaul, Workstream D, 2026-12-06).
//
// One file per provider states its published rate ceilings, largest radius,
// endpoints, licence class and where its coverage is good, each with the page
// it was read from. The governor (server/adsbGovernor.ts) reads its numbers
// from here instead of holding its own literals.
//
// WHAT IS ENABLED. Exactly one provider: adsb.lol. "Enabled" means the
// registry's consumers may send it requests. Every other provider is declared
// and DISABLED. Three of them (airplanes.live, adsb.fi, OpenSky with
// credentials) are still called by code paths that predate the registry;
// each declares them under `legacy`, and this module changes none of those
// paths. They move under the registry one at a time, in later changes.
// FlyItalyADSB (2026-12-27) is called by one of those paths too, the sweep
// failover, for its own region and only while its key is set.
//
// THE LICENCE RULE (enableDecision), which no setting can relax:
//   - a "non-commercial" provider never runs while billing signals are
//     present (providerCompliance.billingActive) or in commercial mode;
//   - a "licensed" provider never runs until its licence is held;
//   - while billing signals are present, a "commercial" provider runs only
//     if that class was read in its own terms (licence.termsRead).
//
// AIRCRAFT_MODE = noncommercial | commercial. One declared setting. Billing
// signals force "commercial" whatever it says. It changes nothing in the
// registry's ENABLED set, because the one enabled provider is cleared in both
// modes. It BINDS the paths that predate the registry (legacyCallDecision,
// below): in commercial mode the viewport chain, the gap-fill, the sweep
// failover, the tracked backup and the OpenSky poll send nothing to a
// provider that is not cleared for commercial use. What that costs the live
// map is counted by commercialModeReadout and shown on /api/health.
//
// PURE: no fetch, no secret, no feed-module import. providerCompliance.ts is
// the only import outside this folder (itself dependency-free).

import { activeNonCommercialAircraftProviders, billingActive } from "../../providerCompliance";
import { ADSB_EXCHANGE } from "./adsbexchange";
import { ADSB_FI } from "./adsbfi";
import { ADSB_LOL } from "./adsblol";
import { AIRPLANES_LIVE } from "./airplaneslive";
import { FLYITALY_ADSB } from "./flyitalyadsb";
import { OPENSKY } from "./opensky";
import { US_REPORTS } from "./usreports";
import type { AircraftProviderSpec, ProviderTier } from "./types";

export type { AircraftProviderSpec, GovernorPolicy, LicenceClass, ProviderTier, RateCeilings } from "./types";
export { ADSB_LOL };

/** Every declared provider, the enabled one first. */
export const AIRCRAFT_PROVIDERS: readonly AircraftProviderSpec[] = [
  ADSB_LOL, AIRPLANES_LIVE, ADSB_FI, OPENSKY, FLYITALY_ADSB, US_REPORTS, ADSB_EXCHANGE,
];

export function aircraftProvider(key: string, specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS): AircraftProviderSpec | null {
  return specs.find((p) => p.key === key) ?? null;
}

// ── AIRCRAFT_MODE ────────────────────────────────────────────────────────

export type AircraftMode = "noncommercial" | "commercial";

export interface AircraftModeState {
  /** the mode in force */
  mode: AircraftMode;
  /** why: the setting, billing signals, or neither (default) */
  source: "env" | "billing" | "default";
  /** what AIRCRAFT_MODE asked for, when it is one of the two values */
  requested: AircraftMode | null;
  /** AIRCRAFT_MODE=noncommercial while billing signals are present: billing wins */
  conflict: boolean;
}

/** The mode in force. Billing signals (BILLING_ENABLED=true or a Stripe key)
 *  mean "commercial" whatever AIRCRAFT_MODE says: a setting can make the
 *  chain stricter, never looser. Unset or unreadable = "noncommercial". */
export function aircraftMode(env: NodeJS.ProcessEnv = process.env): AircraftModeState {
  const raw = String(env.AIRCRAFT_MODE ?? "").trim().toLowerCase();
  const requested: AircraftMode | null = raw === "commercial" || raw === "noncommercial" ? raw : null;
  if (billingActive(env)) return { mode: "commercial", source: "billing", requested, conflict: requested === "noncommercial" };
  if (requested) return { mode: requested, source: "env", requested, conflict: false };
  return { mode: "noncommercial", source: "default", requested: null, conflict: false };
}

// ── the licence rule ─────────────────────────────────────────────────────

export interface EnableDecision {
  key: string;
  enabled: boolean;
  /** one plain sentence: why it runs or why it does not */
  reason: string;
}

/** May the registry's consumers send requests to `spec` under `env`? The
 *  declared flag first, then the licence rule. Pure. */
export function enableDecision(spec: AircraftProviderSpec, env: NodeJS.ProcessEnv = process.env): EnableDecision {
  const no = (reason: string): EnableDecision => ({ key: spec.key, enabled: false, reason });
  if (!spec.enabled) return no("declared in the registry, not enabled");
  const billing = billingActive(env);
  const { mode } = aircraftMode(env);
  if (spec.licence.class === "licensed" && !spec.licence.held) {
    return no("its terms require a licence we do not hold");
  }
  if (spec.licence.class === "non-commercial" && (billing || mode === "commercial")) {
    return no(billing
      ? "non-commercial licence: off while billing signals are present"
      : "non-commercial licence: off in commercial mode");
  }
  if (spec.licence.class === "commercial" && !spec.licence.termsRead && (billing || mode === "commercial")) {
    return no("commercial use was not read in the provider's own terms: off until a human has read them");
  }
  return { key: spec.key, enabled: true, reason: `enabled (${spec.licence.name})` };
}

/** The providers that may be sent requests under `env`. */
export function enabledAircraftProviders(
  env: NodeJS.ProcessEnv = process.env,
  specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS,
): AircraftProviderSpec[] {
  return specs.filter((p) => enableDecision(p, env).enabled);
}

// ── legacy paths (callers outside the registry) ──────────────────────────

/** Is a legacy code path calling this provider under `env`? */
export function legacyActive(spec: AircraftProviderSpec, env: NodeJS.ProcessEnv = process.env): boolean {
  if (!spec.legacy) return false;
  return spec.legacy.gatedByEnv.every((k) => !!(env[k] && String(env[k]).trim()));
}

/** Keys of the providers a legacy path calls under `env` whose licence is
 *  not "commercial". Must equal what the compliance tripwire counts
 *  (providerCompliance.activeNonCommercialAircraftProviders): the registry
 *  test holds the two together. */
export function legacyUnclearedProviders(
  env: NodeJS.ProcessEnv = process.env,
  specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS,
): string[] {
  return specs.filter((p) => p.licence.class !== "commercial" && legacyActive(p, env)).map((p) => p.key);
}

/** The compliance tripwire's own list, re-exported so one import serves a caller. */
export function tripwireProviders(env: NodeJS.ProcessEnv = process.env): string[] {
  return activeNonCommercialAircraftProviders(env);
}

// ── tiers ────────────────────────────────────────────────────────────────

/** The published tiers whose daily ceiling equals `perDay` (several plans can
 *  share one figure: adsb.lol's "feeder" and "tower" are both 7,200). */
export function tiersForDailyLimit(spec: AircraftProviderSpec, perDay: number | null): ProviderTier[] {
  if (perDay == null) return [];
  return spec.tiers.filter((t) => t.ceilings.perDay === perDay);
}

/** The declared tier of a provider (never null for a well-formed spec; the registry test checks it). */
export function declaredTier(spec: AircraftProviderSpec): ProviderTier | null {
  return spec.tiers.find((t) => t.name === spec.tier) ?? null;
}

// ── the licence rule for callers that predate the registry (2026-12-06) ──
//
// The viewport chain, the gap-fill, the sweep failover, the tracked backup
// and the OpenSky poll name their providers themselves. Since this rule they
// may only ask a provider that `legacyCallDecision` allows:
//   - a "licensed" provider whose licence is not held: never, in either
//     mode (OpenSky's terms require a written agreement for operational use
//     even when nothing is sold; lead's ruling 2026-12-06);
//   - non-commercial mode: every other provider they name, as before;
//   - commercial mode (AIRCRAFT_MODE=commercial, or billing signals): only a
//     provider that is cleared: class "commercial" read in its own terms, or
//     class "licensed" with the licence held. A provider that is not in the
//     registry at all is refused: nothing is asked before it has a row.
// The request is not sent; the caller counts it (licenceGate.ts).

export interface LegacyCallDecision {
  key: string;
  allowed: boolean;
  /** one plain sentence */
  reason: string;
}

/** Is this provider cleared for commercial use, as the registry records it? */
export function clearedForCommercialUse(spec: AircraftProviderSpec): boolean {
  if (spec.licence.class === "commercial") return spec.licence.termsRead;
  if (spec.licence.class === "licensed") return spec.licence.held;
  return false;
}

export function legacyCallDecision(
  key: string,
  env: NodeJS.ProcessEnv = process.env,
  specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS,
): LegacyCallDecision {
  const m = aircraftMode(env);
  const spec = aircraftProvider(key, specs);
  // a licence that is required and not held: not asked in EITHER mode
  if (spec && spec.licence.class === "licensed" && !spec.licence.held) {
    return { key, allowed: false, reason: "its terms require a licence we do not hold: not asked in either mode until the licence is held" };
  }
  if (m.mode === "noncommercial") return { key, allowed: true, reason: "non-commercial mode: every provider in the chain may be asked" };
  const why = m.source === "billing" ? "billing signals are present" : "AIRCRAFT_MODE=commercial";
  if (!spec) return { key, allowed: false, reason: `not in the provider registry: not asked in commercial mode (${why})` };
  if (clearedForCommercialUse(spec)) return { key, allowed: true, reason: `cleared for commercial use (${spec.licence.name})` };
  const what = spec.licence.class === "non-commercial" ? "its licence is non-commercial" : "commercial use was not read in its own terms";
  return { key, allowed: false, reason: `${what}: not asked in commercial mode (${why})` };
}

export function legacyCallAllowed(key: string, env: NodeJS.ProcessEnv = process.env): boolean {
  return legacyCallDecision(key, env).allowed;
}

/** The declared providers commercial mode does not ask, whatever the mode is now. */
export function notAskedInCommercialMode(specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS): AircraftProviderSpec[] {
  return specs.filter((p) => !clearedForCommercialUse(p));
}

// ── what commercial mode costs: the lost-coverage readout ────────────────

export interface CommercialModeReadout {
  /** is commercial mode in force now? */
  in_force: boolean;
  /** providers commercial mode does not ask, with their class */
  not_asked: { key: string; licence_class: string }[];
  /** aircraft in the worldwide snapshot now; null = no snapshot to read */
  snapshot_rows: number | null;
  /** ... by the provider that served each row */
  rows_by_source: Record<string, number> | null;
  /** rows whose provider commercial mode does not ask */
  rows_from_not_asked: number | null;
  /** that as a share of the snapshot, 0..1; null when the snapshot is empty or unread */
  share_from_not_asked: number | null;
  /** the same in plain words */
  statement: string;
}

/** Pure: what the live map loses in commercial mode, counted on the rows the
 *  worldwide snapshot holds NOW. A row counts as lost when its provider is
 *  one commercial mode does not ask (an unknown provider key counts as lost
 *  too: it has no row in the register). */
export function commercialModeReadout(
  rowsBySource: Record<string, number> | null,
  env: NodeJS.ProcessEnv = process.env,
  specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS,
): CommercialModeReadout {
  const inForce = aircraftMode(env).mode === "commercial";
  const off = notAskedInCommercialMode(specs);
  const not_asked = off.map((p) => ({ key: p.key, licence_class: p.licence.class }));
  // the ones a code path actually names today
  const names = off.filter((p) => p.legacy).map((p) => p.key).join(", ") || "none";
  if (!rowsBySource) {
    return {
      in_force: inForce, not_asked, snapshot_rows: null, rows_by_source: null, rows_from_not_asked: null, share_from_not_asked: null,
      statement: inForce
        ? `Commercial mode is in force: ${names} are not asked. The worldwide snapshot could not be read, so what remains is not counted.`
        : `Commercial mode would stop asking ${names}. The worldwide snapshot could not be read, so the loss is not counted.`,
    };
  }
  const cleared = new Set(specs.filter(clearedForCommercialUse).map((p) => p.key));
  let total = 0;
  let lost = 0;
  const lostFrom: string[] = [];
  for (const [k, n] of Object.entries(rowsBySource)) {
    const c = Number.isFinite(n) && n > 0 ? n : 0;
    total += c;
    if (!cleared.has(k) && c > 0) { lost += c; lostFrom.push(k); }
  }
  const share = total > 0 ? lost / total : null;
  const pct = share == null ? null : Math.round(share * 1000) / 10;
  let statement: string;
  if (inForce) {
    statement = `Commercial mode is in force: ${names} are not asked. The worldwide snapshot holds ${total} aircraft`
      + (lost > 0 ? `, ${lost} of them still from those providers (rows age out within 10 min).` : ", all from cleared providers.")
      + " What the providers that are off would add is not measured while they are off.";
  } else if (total === 0) {
    statement = `Commercial mode would stop asking ${names}. The worldwide snapshot is empty right now, so the loss is not counted.`;
  } else {
    statement = `In commercial mode ${lost} of the ${total} aircraft now in the worldwide snapshot (${pct}%) would not be shown: `
      + (lost > 0
        ? `they come from ${lostFrom.join(", ")}, which commercial mode does not ask.`
        : "every row is from a cleared provider.");
  }
  return {
    in_force: inForce, not_asked, snapshot_rows: total, rows_by_source: { ...rowsBySource },
    rows_from_not_asked: lost, share_from_not_asked: share, statement,
  };
}
