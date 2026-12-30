// FlyItalyADSB (declared 2026-12-06; terms read and wired 2026-12-27).
//
// It is the one provider besides adsb.lol whose own TERMS allow commercial use,
// on every plan, the free one included. Its terms, API documentation and FAQ
// were read on 2026-12-27; on 2026-12-06 only its comparison page answered, so
// the entry then said `termsRead: false` and no request path.
//
// `enabled` stays false: that flag is for the registry's own consumers (the
// governor), which only adsb.lol has. The caller is the sweep failover, for
// Europe and the Middle East (server/flyItalyFeed.ts), and only while
// FLYITALYADSB_API_KEY is set. No key = nothing is sent.

import type { AircraftProviderSpec } from "./types";

/** the ADS-B Exchange v2 format: nautical miles in the path, `ac` rows, `now` in ms */
const API = "https://api.flyitalyadsb.com/api/aircraft/v2";

export const FLYITALY_ADSB: AircraftProviderSpec = {
  key: "flyitalyadsb",
  label: "FlyItalyADSB (ADS-B, community)",
  homepage: "https://flyitalyadsb.com",
  docsUrl: "https://flyitalyadsb.com/data/api/docs/",
  licence: {
    class: "commercial",
    name: "CC BY-SA 4.0",
    summary:
      "Commercial use is allowed on every plan, Free included, inside apps you sell too; a server of ours with a cache is "
      + "fine, and data received may be kept while the credit stays. Share-alike covers a dataset, feed or API built from "
      + "the data, not our code or design. Reselling it in real time as an API or feed needs a written agreement: its rows "
      + "stay out of the archive /api/v1 sells from.",
    termsUrl: "https://flyitalyadsb.com/terms/",
    attribution: "Flight data: FlyItalyADSB (flyitalyadsb.com), CC BY-SA 4.0",
    held: false,
    termsRead: true,
    prohibitedUses: [
      "Reselling or redistributing the data in real time as an API or feed for other people's products without a written agreement.",
      "Working around the limits with several keys or IP addresses for the same use; giving the key to others for their own products.",
      "Safety of life, air traffic control or navigation.",
    ],
  },
  tiers: [
    {
      name: "free",
      requires: "a free key",
      ceilings: { perSecond: null, perMinute: 30, perHour: null, perDay: null, perMonth: 300_000 },
      price: null,
      note: "500 km radius; also 100 a minute per IP. Over a limit the request gets 429 (rate or monthly quota) or 403 (radius), never a charge, and is not counted.",
    },
    {
      name: "pro",
      requires: "paid plan",
      ceilings: { perSecond: null, perMinute: 300, perHour: null, perDay: null, perMonth: 10_000_000 },
      price: "EUR 49 / month + VAT",
      note: "The whole world in one request. Starter (EUR 9) and Production (EUR 149) are the plans either side of it.",
    },
  ],
  tier: "free",
  // 500 km on the free plan = 269.98 nm, rounded down
  maxRadiusNm: 269,
  endpoints: {
    disc: (lat, lon, radiusNm) => `${API}/lat/${lat.toFixed(3)}/lon/${lon.toFixed(3)}/dist/${Math.max(1, Math.min(269, Math.round(radiusNm)))}`,
    hex: (hexes) => `${API}/icao/${hexes.join(",")}`,
    reg: (regs) => `${API}/registration/${regs.map((r) => encodeURIComponent(r)).join(",")}`,
    callsign: (callsign) => `${API}/callsign/${encodeURIComponent(callsign)}`,
    scope: (scope) => `${API}/${scope}`, // "mil" | "ladd" | "pia"
  },
  // X-FIA-Used-Month and X-FIA-Quota-Month on every answer (read by flyItalyFeed.ts)
  quotaHeaders: true,
  coverage: {
    good: ["North America", "Europe"],
    basis: "provider statement",
    note:
      "Its own figures: about 3,200 receivers and about 11,000 aircraft with a position; receivers 45% in Europe, 41% in North "
      + "America (Canada 5%), 7% in Asia with the Middle East, 5% in Australia and New Zealand, 2% in Latin America with Africa. "
      + "The Middle East is therefore thin. Not measured by us.",
  },
  enabled: false,
  legacy: {
    paths: ["server/flyItalyFeed.ts (Europe and the Middle East, asked by server/sweepFailover.ts; and by server/usFeedCheck.ts, off unless US_FEED_CHECK=on)"],
    gatedByEnv: ["FLYITALYADSB_API_KEY"],
  },
  verified: {
    on: "2026-12-27",
    sources: [
      "https://flyitalyadsb.com/terms/ (version of 27 October 2026: licence, uses not allowed, plans)",
      "https://flyitalyadsb.com/data/api/docs/commercial-use/ (commercial use on every plan, own server with a cache, credit line)",
      "https://flyitalyadsb.com/data/api/docs/adsbx-v2/ (request paths, key header, answer format, radius per plan)",
      "https://flyitalyadsb.com/data/api/docs/limits-and-errors/ (limits, response headers, error codes)",
    ],
    unverified: [
      "Coverage: the regional shares are the provider's own; no answer of its API has been seen by us (no key yet).",
      "The exact shape of a live answer: the parser is tested on the example in its documentation.",
    ],
  },
};
