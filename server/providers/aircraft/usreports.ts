// US en-route position reports, from the SWIM feed the site already receives
// for filed routes (declared and wired 2026-12-27; server/usFlightReports.ts).
//
// It is not asked for anything: messages are pushed to our own subscription,
// so there is no request, no pacing and no endpoint here. `enabled` stays
// false for the same reason as FlyItalyADSB's: that flag is for the registry's
// request-sending consumers.
//
// Its agreement was read in full on 2026-12-27: it has no ban on commercial
// use and asks for no delay. What it does ask is enforced, not just noted:
// nothing is shown unless the monthly private-aircraft list is in place and in
// date (server/industryLadd.ts), and the source is not called FAA data
// anywhere a visitor reads its name.

import { NO_CEILINGS, type AircraftProviderSpec } from "./types";

export const US_REPORTS: AircraftProviderSpec = {
  key: "usreports",
  label: "US en-route position reports",
  homepage: "https://scds.swim.faa.gov",
  docsUrl: "https://support.swim.faa.gov",
  licence: {
    class: "commercial",
    name: "SWIM Cloud Distribution Service, Service Access Agreement v1.0",
    summary:
      "Products built on it may be produced and marketed, and no delay is asked for. No aircraft on the monthly LADD industry list may be "
      + "shown, now or for the time it was listed; what is passed on may not be described as FAA data; users are told about outages and that "
      + "it is not for navigation or flight safety.",
    termsUrl: "https://support.swim.faa.gov/hc/en-us/article_attachments/29623502764692",
    attribution: "US en-route position reports. Not for navigation or flight safety.",
    held: false,
    termsRead: true,
    prohibitedUses: [
      "Showing or passing on any registration or call sign while it is on the LADD industry list, and later showing what was recorded while it was.",
      "Describing redistributed data as FAA data.",
      "Use as the sole source for aviation safety, law enforcement or court work.",
    ],
  },
  tiers: [
    {
      name: "subscription",
      requires: "an approved SWIM Cloud Distribution Service subscription",
      ceilings: NO_CEILINGS,
      price: null,
      note: "Pushed to us, not requested. Under 200 GB a day per consumer.",
    },
  ],
  tier: "subscription",
  maxRadiusNm: null,
  endpoints: {},
  quotaHeaders: false,
  coverage: {
    good: ["North America"],
    basis: "provider statement",
    note:
      "Flights the 20 en-route centers of the contiguous United States handle: instrument flight plans, mostly above the airport areas. "
      + "Small aircraft flying without a plan, aircraft on the ground and most traffic close to an airport are not in it.",
  },
  enabled: false,
  // nothing sends it a request: usFlightReports.ts reads what the subscription delivers
  legacy: null,
  verified: {
    on: "2026-12-27",
    sources: [
      "https://support.swim.faa.gov/hc/en-us/article_attachments/29623502764692 (Service Access Agreement v1.0: privacy list, wording, outages, volume)",
      "https://nsrr.faa.gov/sites/default/files/enroute-ad-pub-v2/SFDPS%20Data%20Consumer%20Reference%20Manual%20v2.1.4.pdf (track message fields)",
    ],
    unverified: [
      "How many of the flights carry a registration or a Mode S address: only those can be checked against the private list, so only those are shown.",
    ],
  },
};
