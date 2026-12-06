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
//
// THE LICENCE RULE (enableDecision), which no setting can relax:
//   - a "non-commercial" provider never runs while billing signals are
//     present (providerCompliance.billingActive) or in commercial mode;
//   - a "licensed" provider never runs until its licence is held;
//   - while billing signals are present, a "commercial" provider runs only
//     if that class was read in its own terms (licence.termsRead).
//
// AIRCRAFT_MODE = noncommercial | commercial. One declared setting. Billing
// signals force "commercial" whatever it says. Today it changes nothing in
// the registry's output, because the one enabled provider is cleared in both
// modes. It does NOT yet switch off the legacy paths: the health block says
// so in plain words while the mode is commercial (the MONETIZATION TRIPWIRE
// keeps degrading /api/health for them, as before).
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
import type { AircraftProviderSpec, ProviderTier } from "./types";

export type { AircraftProviderSpec, GovernorPolicy, LicenceClass, ProviderTier, RateCeilings } from "./types";
export { ADSB_LOL };

/** Every declared provider, the enabled one first. */
export const AIRCRAFT_PROVIDERS: readonly AircraftProviderSpec[] = [
  ADSB_LOL, AIRPLANES_LIVE, ADSB_FI, OPENSKY, FLYITALY_ADSB, ADSB_EXCHANGE,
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
