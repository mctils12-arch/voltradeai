// OpenSky Network — DECLARED, NOT ENABLED in the registry (2026-12-06).
//
// LICENCE CLASS "licensed", not "non-commercial": its terms require a written
// licence for ANY operational use of the REST API ("integration into a live
// product, service, or automated system (even if only internal)"), whoever
// the user is. So it can run in neither mode until a human holds that
// licence and sets `licence.held`.
//
// The legacy path (server/openskyGlobal.ts) runs only while both credentials
// are configured; on 2026-12-06 production reported them not set.

import type { AircraftProviderSpec } from "./types";

export const OPENSKY: AircraftProviderSpec = {
  key: "opensky",
  label: "OpenSky Network (states/all)",
  homepage: "https://opensky-network.org",
  docsUrl: "https://openskynetwork.github.io/opensky-api/rest.html",
  licence: {
    class: "licensed",
    name: "OpenSky General Terms of Use & Data License Agreement",
    summary:
      "Granted for non-profit research and non-profit education only. Any use by a for-profit or commercial entity, and "
      + "any operational use of the REST API in a live product, service or automated system (even internal, even "
      + "non-profit), needs a written licence from OpenSky Network. Registering several accounts to get more requests is forbidden.",
    termsUrl: "https://opensky-network.org/about/terms-of-use",
    attribution: "The OpenSky Network, https://opensky-network.org",
    held: false,
    termsRead: true,
  },
  // CREDITS, not requests, per endpoint family and per day. /states/all costs
  // 1 credit for a box of at most 25 square degrees, 2 up to 100, 3 up to 400
  // and 4 above that or for the whole world.
  tiers: [
    { name: "anonymous", requires: "nothing (counted per IP)", unit: "credits", ceilings: { perSecond: null, perMinute: null, perHour: null, perDay: 400 }, price: null, note: "10 s time resolution." },
    { name: "standard", requires: "a free account (OAuth2 client credentials)", unit: "credits", ceilings: { perSecond: null, perMinute: null, perHour: null, perDay: 4_000 }, price: null, note: "5 s time resolution; 1,000 whole-world queries a day." },
    { name: "feeder", requires: "an account with a receiver at 30% uptime or more that month", unit: "credits", ceilings: { perSecond: null, perMinute: null, perHour: null, perDay: 8_000 }, price: null, note: "2,000 whole-world queries a day." },
    { name: "licensed", requires: "a written licence from OpenSky Network", unit: "credits", ceilings: { perSecond: null, perMinute: null, perHour: 14_400, perDay: null }, price: "not published (by agreement)" },
  ],
  tier: "standard",
  maxRadiusNm: null,
  endpoints: {
    world: "https://opensky-network.org/api/states/all",
  },
  quotaHeaders: true, // X-Rate-Limit-Remaining; on 429, X-Rate-Limit-Retry-After-Seconds
  coverage: {
    good: [],
    basis: "not established",
    note: "Its own receiver network; no per-region figure was read from its documentation, and it does not run here, so nothing is measured.",
  },
  enabled: false,
  legacy: {
    paths: ["server/openskyGlobal.ts (worldwide states/all poll into the snapshot)"],
    gatedByEnv: ["OPENSKY_CLIENT_ID", "OPENSKY_CLIENT_SECRET"],
  },
  verified: {
    on: "2026-12-06",
    sources: [
      "https://openskynetwork.github.io/opensky-api/rest.html (credit tiers, credit cost by box size, headers, time resolution)",
      "https://opensky-network.org/about/terms-of-use (section 1 LICENSE; section 3 USE RESTRICTIONS (v) and (vi))",
      "production, 2026-12-06: coverage.opensky.enabled false (credentials not set)",
    ],
    unverified: ["The price of a licence: none is published."],
  },
};
