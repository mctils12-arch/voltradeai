// The /api/health block for the aircraft providers (Workstream D, 2026-12-06):
// for every ENABLED provider, what was used against its ceiling per minute and
// per day; for every other declared provider, why it is off and whether a
// legacy code path still calls it.
//
// Same contract as the `feeds`, `jobs` and `charts` checks: informational.
// It never flips the top-level `status` and never touches the HTTP code
// (server/healthGate.ts decides that from server + database alone). It names
// no secret: `key_configured` is a boolean.

import { adsbLolGovernor, type UpstreamGovernor } from "../../adsbGovernor";
import {
  AIRCRAFT_PROVIDERS, aircraftMode, enableDecision, legacyActive, legacyUnclearedProviders, tiersForDailyLimit,
  type AircraftProviderSpec,
} from "./index";

export interface ProviderUsageBlock {
  licence_class: string;
  licence: string;
  /** the published tier(s) whose daily ceiling equals the live limit; the declared tier while no limit was read */
  tier: string[];
  tier_basis: "the provider's response headers" | "declared (no response has stated a limit yet)";
  key_configured: boolean;
  quota_mode: string;
  per_minute: {
    /** responses this process received in the last 60 s */
    used: number;
    /** the ceiling in force: the provider's published per-minute figure for the tier when there is one and it is lower, else ours */
    ceiling: number;
    ceiling_basis: string;
    /** the provider's published per-minute figure for the tier; null = none published */
    provider_ceiling: number | null;
    /** our own total ceiling (ADSB_TOTAL_RPS_CEILING x 60) */
    our_ceiling: number;
  };
  per_day: {
    /** the provider's own count (limit minus remaining), null until a response has stated both */
    used: number | null;
    /** the provider's daily limit as its response headers state it; null until one has */
    ceiling: number | null;
    remaining: number | null;
    /** responses this process counted since 00:00 UTC or boot, whichever is later */
    answered_to_this_process: number;
    utc_day: string;
    reset_at: number | null;
    exhausted: boolean;
  };
  /** requests the lanes did NOT send because of the quota, since boot */
  requests_skipped_quota: number;
}

export interface AircraftProvidersHealth {
  status: "ok" | "warning";
  detail?: string;
  mode: string;
  mode_source: string;
  /** AIRCRAFT_MODE asked for noncommercial while billing signals are present */
  mode_conflict: boolean;
  enabled: string[];
  providers: Record<string, ProviderUsageBlock>;
  /** declared, not enabled: licence class, why off, and whether a legacy path calls it today */
  disabled: { key: string; licence_class: string; reason: string; legacy_path_active: boolean }[];
  /** providers a legacy path calls today whose licence is not commercial (what the licensing check watches) */
  legacy_uncleared: string[];
  gates_top_level_status: false;
}

function usageBlock(spec: AircraftProviderSpec, gov: UpstreamGovernor, now: number): ProviderUsageBlock {
  const u = gov.usage(now);
  const q = gov.quotaStats(now);
  const live = tiersForDailyLimit(spec, u.day.limit);
  const tierNames = live.length ? live.map((t) => t.name) : [spec.tier];
  // several plans can share a daily figure: the lowest published per-minute figure among them is the safe one
  const published = live.map((t) => t.ceilings.perMinute).filter((n): n is number => n != null);
  const providerCeiling = published.length ? Math.min(...published) : null;
  const ours = u.minute.our_ceiling;
  const usesProvider = providerCeiling != null && providerCeiling < ours;
  return {
    licence_class: spec.licence.class,
    licence: spec.licence.name,
    tier: tierNames,
    tier_basis: live.length ? "the provider's response headers" : "declared (no response has stated a limit yet)",
    key_configured: q.key_configured,
    quota_mode: q.mode,
    per_minute: {
      used: u.minute.used,
      ceiling: usesProvider ? providerCeiling! : ours,
      ceiling_basis: usesProvider
        ? `${spec.label} publishes ${providerCeiling} a minute for this tier`
        : providerCeiling != null
          ? `our own ceiling (${ours} a minute), under the provider's published ${providerCeiling}`
          : `our own ceiling (${ours} a minute); the provider publishes no per-minute figure for this tier`,
      provider_ceiling: providerCeiling,
      our_ceiling: ours,
    },
    per_day: {
      used: u.day.used,
      ceiling: u.day.limit,
      remaining: u.day.remaining,
      answered_to_this_process: u.day.answered_to_this_process,
      utc_day: u.day.utc_day,
      reset_at: u.day.reset_at,
      exhausted: q.exhausted,
    },
    requests_skipped_quota: q.requests_skipped_quota,
  };
}

/** The block. `governors` maps a provider key to its governor; today only
 *  adsb.lol has one. An enabled provider without a governor is reported with
 *  a warning rather than left out. */
export function aircraftProvidersHealth(
  now: number = Date.now(),
  env: NodeJS.ProcessEnv = process.env,
  governors: Record<string, UpstreamGovernor> = { adsblol: adsbLolGovernor },
  specs: readonly AircraftProviderSpec[] = AIRCRAFT_PROVIDERS,
): AircraftProvidersHealth {
  const m = aircraftMode(env);
  const providers: Record<string, ProviderUsageBlock> = {};
  const enabled: string[] = [];
  const disabled: AircraftProvidersHealth["disabled"] = [];
  const warnings: string[] = [];
  for (const spec of specs) {
    const d = enableDecision(spec, env);
    if (!d.enabled) {
      disabled.push({ key: spec.key, licence_class: spec.licence.class, reason: d.reason, legacy_path_active: legacyActive(spec, env) });
      continue;
    }
    enabled.push(spec.key);
    const gov = governors[spec.key];
    if (!gov) { warnings.push(`${spec.key} is enabled but has no governor: its use is not counted`); continue; }
    providers[spec.key] = usageBlock(spec, gov, now);
  }
  const legacy = legacyUnclearedProviders(env, specs);
  if (m.conflict) warnings.push("AIRCRAFT_MODE=noncommercial is set while billing signals are present: commercial mode is in force");
  if (m.mode === "commercial" && legacy.length) {
    warnings.push(
      `commercial mode does not yet switch off the code paths that predate the registry: ${legacy.join(", ")} `
      + "(non-commercial or unlicensed) can still be called; see the licensing check",
    );
  }
  return {
    status: warnings.length ? "warning" : "ok",
    ...(warnings.length ? { detail: warnings.join("; ") } : {}),
    mode: m.mode,
    mode_source: m.source,
    mode_conflict: m.conflict,
    enabled,
    providers,
    disabled,
    legacy_uncleared: legacy,
    gates_top_level_status: false,
  };
}
