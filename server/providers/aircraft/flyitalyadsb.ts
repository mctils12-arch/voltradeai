// FlyItalyADSB — DECLARED, NOT ENABLED (2026-12-06). Nothing in this server
// calls it. It is the one other provider whose own pages state that commercial
// use is allowed on the free plan; that statement was read on the provider's
// comparison page, NOT in a terms-of-service document (its API page answered
// 403 to this session), so it stays off until a human has read the terms.

import type { AircraftProviderSpec } from "./types";

export const FLYITALY_ADSB: AircraftProviderSpec = {
  key: "flyitalyadsb",
  label: "FlyItalyADSB (ADS-B, community)",
  homepage: "https://flyitalyadsb.com",
  docsUrl: "https://flyitalyadsb.com/en/dati/confronto/",
  licence: {
    class: "commercial",
    name: "CC BY-SA 4.0 (the provider's own statement)",
    summary:
      "\"Commercial use is allowed on every plan, Free included, within its limits, inside apps and devices you sell too. "
      + "One attribution line is enough (CC BY-SA 4.0).\" Reselling the data as an API or feed, an SLA, more than 25 "
      + "watched aircraft or more volume \"are agreed case by case\": our /api/v1 product would be a resale and needs that agreement.",
    termsUrl: "https://flyitalyadsb.com/en/dati/confronto/",
    attribution: "FlyItalyADSB (CC BY-SA 4.0)",
    held: false,
    termsRead: false,
  },
  tiers: [
    {
      name: "free",
      requires: "a free key by email",
      ceilings: { perSecond: null, perMinute: 30, perHour: null, perDay: null, perMonth: 300_000 },
      price: null,
      note: "500 km radius. Over a limit the request gets 429 (rate or monthly quota) or 403 (radius), never a charge.",
    },
    {
      name: "pro",
      requires: "paid plan (free for feeders, for non-commercial use)",
      ceilings: { perSecond: null, perMinute: 300, perHour: null, perDay: null, perMonth: 10_000_000 },
      price: "EUR 49 / month + VAT",
      note: "The whole world in one request. Plans start at EUR 9 / month; the tiers between were not read.",
    },
  ],
  tier: "free",
  // 500 km on the free plan = 269.98 nm, rounded down
  maxRadiusNm: 269,
  // base URLs api.flyitalyadsb.com/v2 (own format) and
  // api.flyitalyadsb.com/api/aircraft/v2 (ADS-B Exchange v2 format); the
  // request paths were not read from its documentation, so none is declared
  endpoints: {},
  quotaHeaders: false,
  coverage: {
    good: ["North America", "Europe"],
    basis: "provider statement",
    note:
      "Its own figures: about 3,200 receivers and about 11,000 aircraft with a position, \"mostly North America (41%) and "
      + "Europe (45%)\"; of receivers with a declared position 36% are in the United States and 15% in Germany. Not measured by us.",
  },
  enabled: false,
  legacy: null,
  verified: {
    on: "2026-12-06",
    sources: ["https://flyitalyadsb.com/en/dati/confronto/ (plans, limits, commercial-use statement, coverage figures; the provider's own comparison page)"],
    unverified: [
      "The terms of service themselves: the commercial-use statement is the provider's marketing page.",
      "Request paths, authentication header and response headers (its API documentation page answered 403).",
      "Whether CC BY-SA's share-alike reaches a database that merges its rows with ODbL rows.",
    ],
  },
};
