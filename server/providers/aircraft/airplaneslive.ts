// airplanes.live — DECLARED, NOT ENABLED in the registry (2026-12-06).
//
// It is still called by two code paths that predate the registry (`legacy`
// below); this file changes neither. On 2026-12-06 production's one request
// to it was refused with 403 (GET /api/data/aircraft/global,
// coverage.sweep_failover.providers: requests 1, refused 1), as this
// session's network was on 2026-11-17 (research/wishlist.md).

import type { AircraftProviderSpec } from "./types";

const API = "https://api.airplanes.live/v2";

export const AIRPLANES_LIVE: AircraftProviderSpec = {
  key: "airplaneslive",
  label: "airplanes.live (ADS-B, community)",
  homepage: "https://airplanes.live",
  docsUrl: "https://airplanes.live/api-guide/",
  licence: {
    class: "non-commercial",
    name: "airplanes.live terms of use: non-commercial",
    summary:
      "The API guide states \"No SLA, No Uptime Guarantee, Non-Commercial Use\". Commercial access is a separate "
      + "arrangement with the provider (airplanes.live/commercial-use).",
    termsUrl: "https://airplanes.live/terms-of-use/",
    attribution: null,
    held: false,
    termsRead: false,
  },
  tiers: [
    {
      name: "public",
      requires: "per the API guide nothing; in practice the provider answers 403 to addresses that do not feed it and asks to be contacted",
      ceilings: { perSecond: 1, perMinute: null, perHour: null, perDay: null },
      price: null,
    },
  ],
  tier: "public",
  maxRadiusNm: 250,
  endpoints: {
    disc: (lat, lon, radiusNm) => `${API}/point/${lat.toFixed(3)}/${lon.toFixed(3)}/${Math.round(radiusNm)}`,
    hex: (hexes) => `${API}/hex/${hexes.join(",")}`,
    reg: (regs) => `${API}/reg/${regs.map((r) => encodeURIComponent(r)).join(",")}`,
    type: (types) => `${API}/type/${types.map((t) => encodeURIComponent(t)).join(",")}`,
    callsign: (callsign) => `${API}/callsign/${encodeURIComponent(callsign)}`,
    scope: (scope) => `${API}/${scope}`,
  },
  quotaHeaders: false,
  coverage: {
    good: [],
    basis: "not established",
    note: "Community receivers. The provider publishes no receiver or aircraft count per region, and it refuses this server, so nothing is measured.",
  },
  enabled: false,
  legacy: {
    paths: ["server/aircraftViewportRoute.ts (viewport chain, second provider)", "server/sweepFailover.ts (world-sweep failover, second provider)"],
    gatedByEnv: [],
  },
  verified: {
    on: "2026-12-06",
    sources: [
      "https://airplanes.live/api-guide/ (1 request per second, 250 nm, endpoints, \"Non-Commercial Use\")",
      "production, 2026-12-06: api.airplanes.live answered this server 403",
    ],
    unverified: [
      "The terms-of-use page itself (it sits behind a bot check and could not be read): the wording \"internal business use\" and \"commercial use needs approval\" comes from third-party summaries, not from the provider's page.",
      "That the API has been limited to feeder addresses since August 2026: stated by the provider's account on a user forum and by third parties, and consistent with the 403; the API guide still says \"access does not currently require a feeder\".",
      "Any daily ceiling. None is on the API guide.",
    ],
  },
};
