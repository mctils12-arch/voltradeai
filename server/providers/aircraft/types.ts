// The shape of one aircraft-position provider in the registry
// (server/providers/aircraft/index.ts). PURE DATA + pure functions: nothing
// in this folder fetches, reads a secret or imports a feed module, so the
// governor, the compliance tripwire and the tests can all load it.
//
// WHAT A SPEC IS FOR. Until 2026-12-06 each provider's numbers lived where
// they were used: the daily tiers in a comment in adsbGovernor.ts, "1 request
// per second" in three modules, the licence in providerCompliance.ts and in
// research/wishlist.md. A spec states them once, with where each was read and
// on what date, and what could NOT be verified.

/** Who may use the provider's data, as its own terms state it.
 *   - "commercial":     the terms permit commercial use (with their conditions,
 *                       e.g. attribution / share-alike);
 *   - "non-commercial": the terms forbid commercial use without a separate
 *                       agreement. Never runs while billing signals are present
 *                       (MONETIZATION TRIPWIRE, providerCompliance.ts);
 *   - "licensed":       usable only under a written or paid licence. Never runs
 *                       until `licence.held` is true, in either mode. */
export type LicenceClass = "commercial" | "non-commercial" | "licensed";

/** A provider's published request ceilings. null = the provider publishes no
 *  figure for that window (it is NOT "unlimited"). */
export interface RateCeilings {
  perSecond: number | null;
  perMinute: number | null;
  perHour: number | null;
  perDay: number | null;
  /** some providers meter by month */
  perMonth?: number | null;
}

/** One published access tier of a provider. */
export interface ProviderTier {
  /** short machine name, unique within the provider */
  name: string;
  /** what it takes to be on it, in plain words */
  requires: string;
  ceilings: RateCeilings;
  /** what the ceilings count; absent = requests. OpenSky meters CREDITS (a world query costs 4). */
  unit?: "requests" | "credits";
  /** the published price, as published (currency included); null = free */
  price: string | null;
  /** anything the tier changes besides the rate (whole-world endpoint, data caps) */
  note?: string;
}

export interface ProviderLicence {
  class: LicenceClass;
  /** the licence or terms by name ("ODbL 1.0", "terms of use: non-commercial") */
  name: string;
  /** what it means for us, one or two sentences */
  summary: string;
  termsUrl: string;
  /** the attribution line the terms ask for; null when none is stated */
  attribution: string | null;
  /** "licensed" only (ignored for the other classes): do we hold the licence? False until a human says so. */
  held: boolean;
  /** Was the class read in the provider's own terms or licence text (true), or
   *  only on a marketing page / an API guide / a third party's summary (false)?
   *  A "commercial" class that was not read in the terms does not count as
   *  cleared while billing signals are present. */
  termsRead: boolean;
  /** uses the terms forbid outright, whatever the plan (quoted or paraphrased from the terms) */
  prohibitedUses?: string[];
}

/** URL builders for the request kinds a provider offers. A kind that is absent
 *  is not offered (or not documented). Builders are pure. */
export interface ProviderEndpoints {
  /** every aircraft within `radiusNm` of a point */
  disc?: (lat: number, lon: number, radiusNm: number) => string;
  /** aircraft by ICAO hex (one or a comma list) */
  hex?: (hexes: string[]) => string;
  /** aircraft by registration (one or a comma list) */
  reg?: (regs: string[]) => string;
  /** every aircraft of the given ICAO type designators, worldwide */
  type?: (types: string[]) => string;
  /** aircraft by callsign */
  callsign?: (callsign: string) => string;
  /** a named worldwide scope: "mil" | "ladd" | "pia" */
  scope?: (scope: string) => string;
  /** every aircraft the network sees, in one request */
  world?: string;
}

/** Where the provider's coverage is good. `basis` says how we know; a region
 *  is never listed on a guess. */
export interface ProviderCoverage {
  /** regions with good coverage; empty = not established */
  good: string[];
  basis: "measured" | "provider statement" | "not established";
  note: string;
}

/** What was checked, where and when. */
export interface ProviderVerification {
  /** ISO date the published numbers were read from the provider's own pages */
  on: string;
  /** the provider's own pages the numbers and the licence were read from */
  sources: string[];
  /** what could not be verified from the provider's own documentation */
  unverified: string[];
}

/** Our own pacing rules toward a provider the governor runs (never the
 *  provider's limits: those are `tiers`). */
export interface GovernorPolicy {
  /** the User-Agent every request carries */
  userAgent: string;
  /** env var holding the API key (the NAME; the value is never in the registry) */
  keyEnv: string;
  /** request header the key is sent in */
  keyHeader: string;
  /** background (world sweep) token refill rate, requests / second */
  sweepRps: number;
  /** our total ceiling across all lanes, requests / second */
  totalRpsCeiling: number;
  /** daily limit at or over which the world sweep may use the provider */
  quotaFullMinDaily: number;
  /** share of the daily limit the world sweep may spend ("full" mode) */
  sweepQuotaShare: number;
  /** share of the daily limit the tracked-planes poller may spend ("watched_only" mode) */
  trackedQuotaShare: number;
  /** ... and in "full" mode */
  trackedQuotaShareFull: number;
  /** share of the daily limit the mil/ladd/pia scopes may spend ("full" mode) */
  scopesQuotaShare: number;
  /** the sweep's disc lane asks the provider only from this daily limit */
  discLaneMinDaily: number;
}

/** A code path that calls the provider today WITHOUT going through the
 *  registry's own consumers (most predate it). Declared so that "not enabled in the registry"
 *  can never be read as "not called". */
export interface LegacyUse {
  /** the modules that send the requests */
  paths: string[];
  /** env vars that must ALL be set for the path to run; empty = always on */
  gatedByEnv: string[];
}

export interface AircraftProviderSpec {
  /** the provider key used across the server (snapshot `src`, the chain, compliance) */
  key: string;
  label: string;
  homepage: string;
  docsUrl: string;
  licence: ProviderLicence;
  /** every published tier; `tier` names the one this server is on */
  tiers: ProviderTier[];
  /** the tier this server is on today (for adsb.lol the live response headers decide; this is the declared default) */
  tier: string;
  /** largest radius one disc request may ask for (nautical miles); null = not a disc API */
  maxRadiusNm: number | null;
  endpoints: ProviderEndpoints;
  /** does every response state the remaining quota in its headers? */
  quotaHeaders: boolean;
  coverage: ProviderCoverage;
  /** May the registry's consumers (the governor today; the region router
   *  later) send requests to it? ONE provider is true as of 2026-12-06. */
  enabled: boolean;
  /** our pacing rules; present for a provider the governor runs */
  governor?: GovernorPolicy;
  /** legacy callers outside the registry; null = nothing calls it */
  legacy: LegacyUse | null;
  verified: ProviderVerification;
}

export const NO_CEILINGS: RateCeilings = { perSecond: null, perMinute: null, perHour: null, perDay: null };
