// adsb.fi — DECLARED, NOT ENABLED in the registry (2026-12-06).
//
// It is the provider carrying most of the live map today, through code paths
// that predate the registry (`legacy` below; none is changed here): on
// 2026-12-06 every row of the worldwide snapshot not from an adsb.lol scope
// came from adsb.fi. Until the shared budget (budget.ts) those paths each
// paced themselves: the viewport chain, the coverage gap-fill, the sweep
// failover (0.5 requests a second) and the tracked-planes backup. Measured
// the same day: twelve viewport requests two seconds apart, on top of the
// running failover. After the seventh (a wide one, several discs at once)
// the viewport chain held adsb.fi "in backoff" (a request to it had failed;
// the answer does not say with which status) and the last five viewports
// were answered "aircraft feed unavailable". All four now take their turns
// from ONE budget built from the `public` tier below, at 90% of it.
// 2026-12-27: turns were not enough. It still refused us (429) whenever the
// zoomed-out map was open, at about half its limit, because two requests given
// turns 1.1 s apart can arrive closer than 1 s. They now also leave through one
// lane (lane.ts): one at a time, and one backoff for all four paths.

import type { AircraftProviderSpec } from "./types";

const API = "https://opendata.adsb.fi/api";

export const ADSB_FI: AircraftProviderSpec = {
  key: "adsbfi",
  label: "adsb.fi (ADS-B, community)",
  homepage: "https://adsb.fi",
  docsUrl: "https://github.com/adsbfi/opendata/blob/main/README.md",
  licence: {
    class: "non-commercial",
    name: "adsb.fi open data terms: personal, non-commercial use only",
    summary:
      "\"adsb.fi open data is for personal, non-commercial use only. You may not license, sell, rent, or lease any part "
      + "of the data or the service.\" Commercial use or a higher rate: contact the provider.",
    termsUrl: "https://github.com/adsbfi/opendata/blob/main/README.md#terms",
    attribution: "adsb.fi (https://adsb.fi)",
    held: false,
    termsRead: true,
  },
  tiers: [
    {
      name: "public",
      requires: "nothing (no key)",
      ceilings: { perSecond: 1, perMinute: null, perHour: null, perDay: null },
      price: null,
      note: "Requests answered 400, 401, 403, 404 or 429 count toward the limit; too many invalid requests get the address restricted for a time.",
    },
    {
      name: "feeder",
      requires: "a receiver feeding adsb.fi; access is by the feeder's IP address",
      // one request every 30 s to /v2/snapshot = 2 a minute
      ceilings: { perSecond: null, perMinute: 2, perHour: 120, perDay: 2_880 },
      price: null,
      note: "Adds /v2/snapshot: every aircraft the network sees, refreshed twice a minute, one request every 30 s. The public endpoints keep their 1 request per second.",
    },
  ],
  tier: "public",
  maxRadiusNm: 250,
  endpoints: {
    // the README lists the disc under /v3; this server's legacy paths still
    // call /v2/lat/.../lon/.../dist/..., which answered 200 on 2026-12-06
    disc: (lat, lon, radiusNm) => `${API}/v3/lat/${lat.toFixed(3)}/lon/${lon.toFixed(3)}/dist/${Math.max(1, Math.round(radiusNm))}`,
    hex: (hexes) => `${API}/v2/hex/${hexes.join(",")}`,
    reg: (regs) => `${API}/v2/registration/${regs.map((r) => encodeURIComponent(r)).join(",")}`,
    callsign: (callsign) => `${API}/v2/callsign/${encodeURIComponent(callsign)}`,
    scope: (scope) => `${API}/v2/${scope}`, // "mil" only
    world: `${API}/v2/snapshot`, // feeders only
  },
  quotaHeaders: false,
  coverage: {
    good: [],
    basis: "not established",
    note:
      "Community receivers; no per-region figure is published. Measured only as a whole: on 2026-12-06 its discs returned "
      + "9,764 aircraft into the worldwide snapshot over the 272 of 782 plan discs it refreshed in 10 min.",
  },
  enabled: false,
  legacy: {
    paths: [
      "server/aircraftViewportRoute.ts (viewport chain, third provider)",
      "server/coverageGapFill.ts (zoomed-in gap-fill; second source of the selected-aircraft lane)",
      "server/sweepFailover.ts (world-sweep failover, first provider)",
      "server/trackedBackup.ts (tracked planes' second source)",
      "server/cltGround.ts (Charlotte Douglas ground watch: one 10 nm area every 15 s, 6 AM to midnight there)",
      "server/usFeedCheck.ts (four measuring rounds over the US, counts only; off unless US_FEED_CHECK=on)",
    ],
    gatedByEnv: [],
  },
  verified: {
    on: "2026-12-06",
    sources: [
      "https://github.com/adsbfi/opendata/blob/main/README.md (limits, endpoints, feeder snapshot, terms)",
      "production, 2026-12-06: GET /api/data/aircraft/global coverage.sweep_failover.providers (adsbfi 667 requests, 664 answered, 3 rate-limited)",
    ],
    unverified: [
      "Any daily ceiling: the README states per-second limits only.",
      "The price or terms of a commercial arrangement: \"contact us\", no figure published.",
    ],
  },
};
