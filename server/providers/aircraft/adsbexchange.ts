// ADS-B Exchange — DECLARED, NOT ENABLED (2026-12-06). Nothing calls it.
//
// LICENCE CLASS "licensed": the low-cost Community API cannot be used by this
// platform at all. Its terms define commercial use as "any use by a for-profit
// entity, any use that directly or indirectly generates revenue, or any use
// within a product or service made available to third parties", and add that
// the data "may not be used as an input to, or integrated into, any
// algorithmic trading system, financial instrument pricing model, or
// investment decision platform". This repository runs one. Only the
// Enterprise products (an annual contract, no public price) could apply.

import type { AircraftProviderSpec } from "./types";

export const ADSB_EXCHANGE: AircraftProviderSpec = {
  key: "adsbexchange",
  label: "ADS-B Exchange",
  homepage: "https://www.adsbexchange.com",
  docsUrl: "https://rapidapi.com/adsbx/api/adsbexchange-com1",
  licence: {
    class: "licensed",
    name: "ADS-B Exchange (JETNET) terms; Community API non-commercial, Enterprise by contract",
    summary:
      "Community API: personal, non-commercial research, non-profit education, or non-production internal evaluation only. "
      + "Any commercial use needs written permission or an Enterprise subscription (annual minimum, price on request).",
    termsUrl: "https://rapidapi.com/adsbx/api/adsbexchange-com1",
    attribution: null,
    held: false,
    termsRead: true,
    prohibitedUses: [
      "input to or integration into any algorithmic trading system, financial instrument pricing model or investment decision platform (Community API terms)",
      "any product or service made available to third parties (Community API terms: that is commercial use)",
      "government or military end customers; air traffic control",
    ],
  },
  tiers: [
    {
      name: "community",
      requires: "a RapidAPI subscription",
      ceilings: { perSecond: null, perMinute: null, perHour: null, perDay: null, perMonth: 10_000 },
      price: "USD 10 / month; USD 0.0015 per request over 10,000; 10,240 MB a month then USD 0.001 per MB",
      note: "RapidAPI lists the per-second rate limit as \"No Limit\"; the month is the cap.",
    },
    {
      name: "enterprise",
      requires: "an annual contract with ADS-B Exchange",
      ceilings: { perSecond: null, perMinute: null, perHour: null, perDay: null },
      price: "not published (quote)",
      note: "Commercial licensing, the whole world in one request, history.",
    },
  ],
  tier: "community",
  maxRadiusNm: 250,
  // RapidAPI routes: host and paths come with the subscription, so none is declared
  endpoints: {},
  quotaHeaders: false,
  coverage: {
    good: [],
    basis: "not established",
    note: "Its own figure: over 15,000 aircraft tracked from over 14,000 active feeds; no figure per region. Not measured by us.",
  },
  enabled: false,
  legacy: null,
  verified: {
    on: "2026-12-06",
    sources: [
      "https://rapidapi.com/adsbx/api/adsbexchange-com1 (terms, 250 nm endpoints)",
      "https://rapidapi.com/adsbx/api/adsbexchange-com1/pricing (USD 10 / month, 10,000 requests, overage)",
      "https://www.adsbexchange.com/data/ (Enterprise: annual subscription, no one-time extracts)",
    ],
    unverified: ["The Enterprise price."],
  },
};
