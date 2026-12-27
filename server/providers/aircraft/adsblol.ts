// adsb.lol — the ONE provider the registry enables (2026-12-06), and the only
// free provider whose licence (ODbL 1.0) allows commercial use.
//
// Every number below was read from adsb.lol's own pages on 2026-12-06 (the
// API page was last updated 2026-12-04) or from this server's own governor
// reading adsb.lol's response headers (`x-ratelimit-limit: 500, 500;w=86400`,
// production 2026-12-06: limit 500, no key configured).
//
// THE `governor` BLOCK is OUR pacing toward adsb.lol, not its limits. These
// are the values adsbGovernor.ts held as literals until this file existed;
// adsbGovernor.ts now reads them from here, and
// server/aircraftProviderRegistry.test.ts pins each to its previous value.

import type { AircraftProviderSpec } from "./types";

const API = "https://api.adsb.lol";

export const ADSB_LOL: AircraftProviderSpec = {
  key: "adsblol",
  label: "adsb.lol (ADS-B, community)",
  homepage: "https://www.adsb.lol",
  docsUrl: "https://www.adsb.lol/docs/open-data/api",
  licence: {
    class: "commercial",
    name: "ODbL 1.0",
    summary:
      "Open Database License: reuse is allowed, commercial reuse included, with attribution and share-alike on "
      + "derived databases. Free keys carry no commercial guarantee of capacity (adsb.lol/request: \"free keys: no "
      + "commercial guarantees. best-effort.\").",
    termsUrl: "https://opendatacommons.org/licenses/odbl/1-0/",
    attribution: "adsb.lol (ODbL 1.0)",
    held: false,
    termsRead: true,
  },
  // Sub-day windows exist on every keyed tier (30 s / minute / hour) and
  // "allow bursts above the daily rate"; the paid tiers also publish a WEEKLY
  // and a MONTHLY allowance that is far below 30 x the daily figure
  // (adsb.lol/sponsor: "the monthly request and data allowances are the total
  // you can use in a month"). The governor models the daily window only.
  tiers: [
    {
      name: "anonymous",
      requires: "nothing: no key (counted per IP), or a 30-day anonymous key",
      ceilings: { perSecond: null, perMinute: null, perHour: null, perDay: 500 },
      price: null,
    },
    {
      name: "adhoc",
      requires: "a free key from the request form (adsb.lol/request), issued by hand",
      ceilings: { perSecond: null, perMinute: null, perHour: null, perDay: 1_000 },
      price: null,
    },
    {
      name: "feeder",
      requires: "a receiver that has fed adsb.lol for a couple of weeks; the key is issued to the address the receiver connects from",
      ceilings: { perSecond: null, perMinute: 144, perHour: 7_200, perDay: 7_200, perMonth: 72_000 },
      price: null,
      note:
        "Same limits as the paid \"tower\" plan (adsb.lol/sponsor: \"feeder: tower free: 72,000 requests and 20 GB\"), so the "
        + "MONTH holds 72,000 requests, about 2,400 a day sustained. Also opens the raw re-api (re-api.adsb.lol), reachable "
        + "only from the receiver's own IP address, where the whole-world snapshot may be asked twice a minute.",
    },
    {
      name: "clearance",
      requires: "sponsor plan",
      ceilings: { perSecond: null, perMinute: 72, perHour: 3_600, perDay: 6_000, perMonth: 24_000 },
      price: "EUR 20 / month (billed USD 24 through GitHub Sponsors)",
    },
    {
      name: "tower",
      requires: "sponsor plan (free for feeders)",
      ceilings: { perSecond: null, perMinute: 144, perHour: 7_200, perDay: 7_200, perMonth: 72_000 },
      price: "EUR 50 / month (billed USD 60)",
    },
    {
      name: "approach",
      requires: "sponsor plan",
      ceilings: { perSecond: null, perMinute: 360, perHour: 12_000, perDay: 18_000, perMonth: 180_000 },
      price: "EUR 99 / month (billed USD 119)",
    },
    {
      name: "center",
      requires: "sponsor plan",
      ceilings: { perSecond: null, perMinute: 720, perHour: 43_200, perDay: 96_000, perMonth: 960_000 },
      price: "EUR 499 / month or EUR 4,990 / year (billed USD 599 / month)",
      note: "Adds the whole world in one request (60 a minute, counted apart from the plan's request limits).",
    },
    {
      name: "oceanic",
      requires: "sponsor plan",
      ceilings: { perSecond: null, perMinute: 1_440, perHour: 86_400, perDay: 360_000, perMonth: 3_600_000 },
      price: "EUR 999 / month or EUR 9,990 / year (billed USD 1,199 / month)",
      note: "Whole world in one request (120 a minute) and a real-time stream.",
    },
  ],
  tier: "anonymous",
  maxRadiusNm: 250,
  endpoints: {
    disc: (lat, lon, radiusNm) => `${API}/v2/point/${lat.toFixed(3)}/${lon.toFixed(3)}/${Math.round(radiusNm)}`,
    hex: (hexes) => `${API}/v2/hex/${hexes.join(",")}`,
    reg: (regs) => `${API}/v2/reg/${regs.map((r) => encodeURIComponent(r)).join(",")}`,
    type: (types) => `${API}/v2/type/${types.map((t) => encodeURIComponent(t)).join(",")}`,
    callsign: (callsign) => `${API}/v2/callsign/${encodeURIComponent(callsign)}`,
    scope: (scope) => `${API}/v2/${scope}`,
    // the whole world in one request exists on the "center" / "oceanic" plans
    // and, for feeders, on re-api.adsb.lol from the receiver's own address
  },
  quotaHeaders: true,
  coverage: {
    good: [],
    basis: "not established",
    note:
      "Community receivers, so coverage follows its feeders. adsb.lol states about 6,080 aircraft tracked at once and 12,906 "
      + "contributing connections (its about page, read 2026-12-06) and no figure per region. Not measured per region by us: "
      + "the world sweep has sent adsb.lol nothing since the daily quota was found (2026-11-17).",
  },
  enabled: true,
  governor: {
    userAgent: "voltradeai-datacore/1.0 (+https://voltradeai.com)",
    keyEnv: "ADSBLOL_API_KEY",
    keyHeader: "x-api-key",
    sweepRps: 0.4,
    totalRpsCeiling: 1.0,
    quotaFullMinDaily: 5000,
    sweepQuotaShare: 0.6,
    trackedQuotaShare: 0.4,
    trackedQuotaShareFull: 0.25,
    scopesQuotaShare: 0.1,
    discLaneMinDaily: 20000,
  },
  legacy: null,
  verified: {
    on: "2026-12-06",
    sources: [
      "https://www.adsb.lol/docs/open-data/api (limits, key header, licence; updated 2026-12-04)",
      "https://api.adsb.lol/ (endpoints, 250 nm, metered vs free paths)",
      "https://www.adsb.lol/sponsor (paid plans, windows, prices)",
      "https://www.adsb.lol/docs/feeders-only/re-api (feeder whole-world snapshot, twice a minute)",
      "https://www.adsb.lol/receiver (feeder key: issued to the receiver's address, after a couple of weeks of feeding)",
      "production governor, 2026-12-06: x-ratelimit-limit 500, key_configured false",
    ],
    unverified: [
      "Whether the feeder key's month is capped at 72,000 requests: the sponsor page says so (feeder = tower), while the API page lists the feeder key as 7,200/day and says \"there is no weekly or monthly quota\".",
      "The feeder data cap: the API docs page says 2 GB a day, api.adsb.lol says 20 GB a month.",
      "Whether the re-api whole-world snapshot counts against either cap.",
    ],
  },
};
