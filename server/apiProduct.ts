/**
 * apiProduct.ts — the /api/v1 data-product foundation (throughput/API
 * directive 2026-07-04). Everything buildable PRE-REVENUE: versioned read
 * endpoints over the datacore archives, API-key auth scaffolding, per-key
 * rate limits, and usage metering from day one. The last mile (key sales,
 * billing, pricing enablement) waits for the human's go on the
 * MONETIZATION READINESS CHECKLIST (wishlist.md) — nothing here charges,
 * bills, or gates payment.
 *
 * Pre-revenue key issuance: keys are ENV-SEEDED only (API_PRODUCT_KEYS =
 * "key:label:tier,key2:label2:tier2"). No signup flow exists on purpose —
 * issuance binds to billing later, per the checklist.
 *
 * LICENSE MARKS: every response envelope names the license of what it
 * carries (the resell-vs-display audit in wishlist.md) — ODbL share-alike
 * for aircraft-derived data, conditional for AIS-derived, public-domain
 * for US-gov streams. Endpoints over gated SIGNALS (tank-fill, entity
 * timelines) do not exist until their ladder gates pass.
 *
 * Pure module: no express, no db imports (the auth.ts import hangs the
 * test runner — standing rule); storage/metering writers injected or
 * fs-appended under the archive base like every other stream.
 */
import fs from "fs";
import path from "path";
import crypto from "crypto";
import { archiveBaseDir } from "./datacoreArchive";

export type ApiTier = "dev" | "pro" | "enterprise";
export interface ApiKeyInfo { label: string; tier: ApiTier }

/** Per-tier limits — {perMinute, perDay}. Enterprise is contract-shaped
 *  later; scaffolding keeps it finite so a leaked key can't melt the box. */
export const TIER_LIMITS: Record<ApiTier, { perMinute: number; perDay: number }> = {
  dev: { perMinute: 60, perDay: 10_000 },
  pro: { perMinute: 600, perDay: 100_000 },
  enterprise: { perMinute: 3_000, perDay: 1_000_000 },
};

export function parseApiKeys(env: NodeJS.ProcessEnv = process.env): Map<string, ApiKeyInfo> {
  const out = new Map<string, ApiKeyInfo>();
  for (const part of (env.API_PRODUCT_KEYS || "").split(",")) {
    const [key, label, tier] = part.trim().split(":");
    if (!key || key.length < 12) continue; // refuse trivially guessable keys
    out.set(key, { label: label || "unlabeled", tier: (["dev", "pro", "enterprise"].includes(tier) ? tier : "dev") as ApiTier });
  }
  return out;
}

const MINUTE_MS = 60_000;
const DAY_MS = 86_400_000;

export interface RateGate {
  ok: boolean;
  /** what the two rolling windows still allow after this request */
  remainingMinute: number;
  remainingDay: number;
  /** when refused: the window that refused, and the wait until a request fits again */
  limitedBy?: "minute" | "day";
  retryAfterSec?: number;
}

/** Sliding-window limiter (rolling minute + rolling 24 hours per key).
 *  Pure/testable: caller supplies now. */
export function makeRateLimiter() {
  const hits = new Map<string, number[]>();
  return {
    allow(key: string, tier: ApiTier, now = Date.now()): RateGate {
      const lim = TIER_LIMITS[tier];
      const arr = (hits.get(key) || []).filter((t) => now - t < DAY_MS);
      const lastMin = arr.filter((t) => now - t < MINUTE_MS);
      const remainingMinute = Math.max(0, lim.perMinute - lastMin.length);
      const remainingDay = Math.max(0, lim.perDay - arr.length);
      if (!remainingMinute || !remainingDay) {
        // the oldest request in a full window is the one that makes room when it leaves
        const waitMin = remainingMinute ? 0 : lastMin[0] + MINUTE_MS - now;
        const waitDay = remainingDay ? 0 : arr[0] + DAY_MS - now;
        return {
          ok: false, remainingMinute, remainingDay, limitedBy: waitDay > waitMin ? "day" : "minute",
          retryAfterSec: Math.max(1, Math.ceil(Math.max(waitMin, waitDay) / 1000)),
        };
      }
      arr.push(now);
      hits.set(key, arr);
      return { ok: true, remainingMinute: remainingMinute - 1, remainingDay: remainingDay - 1 };
    },
    size() { return hits.size; },
  };
}

/** What every keyed answer says about the key's limits. */
export function rateLimitHeaders(gate: RateGate, tier: ApiTier): Record<string, string> {
  const lim = TIER_LIMITS[tier];
  return {
    "X-RateLimit-Limit": String(lim.perMinute),
    "X-RateLimit-Remaining": String(gate.remainingMinute),
    "X-RateLimit-Limit-Day": String(lim.perDay),
    "X-RateLimit-Remaining-Day": String(gate.remainingDay),
    ...(gate.retryAfterSec === undefined ? {} : { "Retry-After": String(gate.retryAfterSec) }),
  };
}

/** Keys never land raw in logs/archives — hash for metering identity. */
export function keyId(key: string): string {
  return crypto.createHash("sha256").update(key).digest("hex").slice(0, 12);
}

/** Usage metering: day-JSONL under the archive base (a stream like any
 *  other — manifested in datacore/manifests/apiusage.json). */
export function meterUsage(rec: { key: string; endpoint: string; status: number; tier: ApiTier },
                           baseDir?: string, nowMs?: number): void {
  const base = baseDir || archiveBaseDir();
  const dir = path.join(base, "apiusage");
  const now = nowMs ?? Date.now();
  try {
    fs.mkdirSync(dir, { recursive: true });
    fs.appendFileSync(path.join(dir, `${new Date(now).toISOString().slice(0, 10)}.jsonl`),
      JSON.stringify({ t: Math.floor(now / 1000), k: keyId(rec.key), e: rec.endpoint, s: rec.status, ti: rec.tier }) + "\n");
  } catch {}
}

/** The resell-vs-display audit, applied per endpoint (wishlist checklist
 *  item 2). Every v1 response carries its mark — honesty travels with the
 *  data. */
export const LICENSE_MARKS: Record<string, { license: string; attribution: string; resell: "ok" | "share-alike" | "conditional" }> = {
  "tracks/aircraft": {
    license: "ODbL 1.0 share-alike (adsb.lol-derived database) + non-commercial fallback sources until the monetization switch",
    attribution: "adsb.lol + airplanes.live + adsb.fi",
    resell: "share-alike",
  },
  "tracks/vessels": {
    license: "aisstream.io terms (redistribution CONDITIONAL — re-verify at monetization switch); Fintraffic/Digitraffic CC BY 4.0; Kystverket NLOD 2.0",
    attribution: "aisstream.io; Fintraffic / digitraffic.fi, CC BY 4.0; Contains data under the Norwegian licence for Open Government data (NLOD) distributed by Kystverket",
    resell: "conditional",
  },
  "tracks/trains": {
    license: "CC BY 4.0 (Digitraffic) + NLOD (Entur)",
    attribution: "Digitraffic Finland + Entur Norway",
    resell: "ok",
  },
  "stats/portdwell": {
    license: "derived from AIS positions — inherits aisstream conditionality",
    attribution: "VolTradeAI datacore over aisstream.io",
    resell: "conditional",
  },
  "stats/shadow": {
    license: "derived from AIS positions — inherits aisstream conditionality",
    attribution: "VolTradeAI datacore over aisstream.io",
    resell: "conditional",
  },
  "stats/archive": {
    license: "VolTradeAI operational metadata",
    attribution: "VolTradeAI datacore",
    resell: "ok",
  },
  "replay/window": {
    license: "VolTradeAI operational metadata (which hours/days our own archives hold, and where). The data each row points to carries its own mark: tracks/aircraft, tracks/vessels, tracks/trains, and the NASA FIRMS / NWS / USGS archives behind the snapshot read.",
    attribution: "VolTradeAI datacore",
    resell: "ok",
  },
  disruptions: {
    license: "RAW detections derived from three sources, each keeping its own terms: GPS integrity cells from our aircraft archive (adsb.lol ODbL 1.0 primary, non-commercial fallbacks where present), strait crossings from our AIS archive (aisstream.io free terms; gate lines IHO S-23 (1953) digitized by Sieger 2012, PANGAEA, CC BY 3.0), and FAA-declared programs (nasstatus.faa.gov, US government work, public domain). Each event names its source.",
    attribution: "VolTradeAI datacore (adsb.lol; aisstream.io; IHO S-23 via PANGAEA, CC BY 3.0; FAA National Airspace System Status)",
    resell: "conditional",
  },
  graph: {
    license: "derived from EDGAR Form 4 filings, entity_map, and our own AIS position archive — inherits aisstream conditionality via calls_at edges",
    attribution: "VolTradeAI datacore (SEC EDGAR, GEM ownership, aisstream.io)",
    resell: "conditional",
  },
  "stats/plant-operations": {
    license: "U.S. EPA Clean Air Markets Division (CAMD) unit-level CEMS reporting — public domain (US federal government work)",
    attribution: "U.S. EPA Clean Air Markets Division (CAMD)",
    resell: "ok",
  },
  "stats/secftd": {
    license: "U.S. SEC CNS fails-to-deliver, half-month files — public domain (US federal government work)",
    attribution: "U.S. Securities and Exchange Commission (CNS fails-to-deliver)",
    resell: "ok",
  },
  "stats/midas": {
    license: "U.S. SEC MIDAS individual-security market-structure metrics, quarterly files — public domain (US federal government work)",
    attribution: "U.S. Securities and Exchange Commission (MIDAS)",
    resell: "ok",
  },
  "stats/occ-volume": {
    license: "The Options Clearing Corporation (OCC) daily cleared-volume report — OCC informational-use terms, NOT US government work product like the CAMD/FTD/MIDAS streams above; redistribution needs OCC permission (bot-internal display + gated derived signals accepted, raw bulk resale needs separate OCC review, unresolved).",
    attribution: "The Options Clearing Corporation (OCC) daily volume",
    resell: "conditional",
  },
  "data/earnings-language": {
    license: "SEC EDGAR 8-K Item 2.02 filing record is public, but each filing's Exhibit 99 press-release TEXT is issuer-authored — NOT U.S. government work product like the CAMD/FTD/MIDAS datasets above. Displayed as-filed for research/transparency use; bulk resale of the extracted text has not been separately rights-cleared.",
    attribution: "Filing company (per record) via SEC EDGAR",
    resell: "conditional",
  },
  "data/appstore-rankings": {
    license: "Apple marketingtools RSS top-chart JSON + iTunes Lookup rating counts — public feeds, CONDITIONAL on low-volume internal use (research/open_questions.md NEW DATA ROOTS #3); a metered, resold-to-external-customers mirror has not been separately confirmed as still within that low-volume terms-of-use envelope, so this stays marked conditional rather than ok like the government-produced CAMD/FTD/MIDAS streams.",
    attribution: "Apple Inc.",
    resell: "conditional",
  },
  "data/github-activity": {
    license: "GitHub REST/Search API — public repository activity is CONDITIONAL under the GitHub API Terms (aggregated, non-personal metrics are an accepted use; server/githubOrgActivity.ts LICENSING note, verified 2026-07-04). A metered, resold-to-external-customers mirror has not been separately confirmed as still within that accepted-use envelope, so this stays marked conditional like the earnings-language/appstore-rankings mirrors, not ok like the government-produced CAMD/FTD/MIDAS streams.",
    attribution: "GitHub, Inc. (public repository activity, aggregated)",
    resell: "conditional",
  },
  "data/crop-conditions": {
    license: "USDA National Agricultural Statistics Service (NASS) QuickStats weekly Crop Progress — public domain (US federal government work), same class as the CAMD/FTD/MIDAS streams above.",
    attribution: "U.S. Department of Agriculture, National Agricultural Statistics Service (QuickStats)",
    resell: "ok",
  },
  "stats/vix-term-structure": {
    license: "Cboe Global Markets informational-use terms (VIX1D/VIX9D/VIX/VIX3M/VIX6M/VVIX daily close) — NOT US government work product like the CAMD/FTD/MIDAS/crop-conditions streams above; redistribution of the raw series needs Cboe permission, same posture as the OCC options-volume stream.",
    attribution: "Cboe Global Markets volatility indices",
    resell: "conditional",
  },
  "stats/nrc-reactor-status": {
    license: "U.S. Nuclear Regulatory Commission Power Reactor Status Reports — public domain (US federal government work), same class as the CAMD/FTD/MIDAS/crop-conditions streams above.",
    attribution: "U.S. Nuclear Regulatory Commission (NRC)",
    resell: "ok",
  },
  "data/13f-holdings": {
    license: "SEC EDGAR 13F-HR institutional-holdings filings — the EDGAR full-text record is public, but each filing (manager identity, holdings table: issuer/CUSIP/shares/value/discretion) is submitted by the reporting institutional manager, NOT authored or computed by the SEC itself like the CAMD/FTD/MIDAS/crop-conditions/NRC streams above; redistribution rights for a resold bulk mirror have not been separately confirmed, same posture as the issuer-authored earnings-language stream.",
    attribution: "SEC EDGAR 13F-HR filings (per reporting institutional manager)",
    resell: "conditional",
  },
  "stats/eu-macro": {
    license: "European macro cluster (ECB Data Portal EUR/USD + €STR + Eurosystem balance sheet; Eurostat EA20 industrial production; Deutsche Bundesbank 10Y Bund yield) — all three source licenses verified verbatim from their own reuse-policy documents at build time (ECB's 'Policy regarding the reuse of ESCB statistics'; Eurostat's copyright notice; Bundesbank's data-license terms): commercial reuse permitted with attribution, same class as the CAMD/FTD/MIDAS/crop-conditions/NRC public-domain US-gov streams above, not conditional like OCC/Cboe/issuer-authored data.",
    attribution: "per-series (each series carries its own required attribution string: ECB statistics / Eurostat sts_inpr_m / Deutsche Bundesbank)",
    resell: "ok",
  },
  "stats/fred-macro": {
    license: "FRED (Federal Reserve Bank of St. Louis) macro regime cluster — 28 of the module's 31 curated series (rates/curve, financial stress, labor, inflation, activity, money & liquidity, commodities/dollar), all Fed- or US-government-produced. The 3 third-party-copyrighted series in the same module (CBOE VIX, ICE BofA HY OAS, UMich Consumer Sentiment) are marked license:'restricted' in fredMacro.ts and are EXCLUDED from this endpoint's payload — internal regime use only, never product-surfaced, same exclusion buildMacroPayload() already applies to the public /api/data/macro route.",
    attribution: "Source: FRED, Federal Reserve Bank of St. Louis",
    resell: "ok",
  },
  "data/bank-failures": {
    license: "FDIC Bank Data API bank-failures event stream (api.fdic.gov/banks/failures) — public domain (US federal government work), same class as the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro streams above.",
    attribution: "Federal Deposit Insurance Corporation (FDIC Bank Data API)",
    resell: "ok",
  },
  "data/clinical-trials": {
    license: "ClinicalTrials.gov API v2 (U.S. National Library of Medicine) industry-sponsored Phase 2/3 primary-completion-date / status CHANGE events, recorded by our own daily snapshot diff — US-government public domain (NLM terms: no restriction on use, attribution requested, no implied NLM endorsement). Dates are sponsor self-reported. The optional ticker/cik fields are OUR identity-only sponsor-name + SIC-sector-lock join, not NLM data.",
    attribution: "ClinicalTrials.gov (U.S. National Library of Medicine); sponsor-to-ticker join by VolTradeAI",
    resell: "ok",
  },
  "data/fda-events": {
    license: "openFDA drugsfda approvals + Federal Register FDA advisory-committee notices — both US-government works in the public domain (openFDA: CC0 data, no key required; Federal Register: US National Archives). Mirrored as published; PDUFA target dates are NOT included (21 CFR 314.430 bars FDA from confirming pending applications) and no estimate is made.",
    attribution: "openFDA (U.S. Food and Drug Administration); Federal Register (U.S. National Archives)",
    resell: "ok",
  },
  "data/treasury-auctions": {
    license: "TreasuryDirect securities/auctioned (TA_WS) results — a US Department of the Treasury government work in the public domain. Mirrored as published, plus one derived field (dealer_take = primary-dealer accepted / competitive accepted) computed from the published columns. No tail metric: when-issued quotes that a tail needs are paid data and are not included.",
    attribution: "U.S. Department of the Treasury (TreasuryDirect)",
    resell: "ok",
  },
  "data/border-waits": {
    license: "U.S. Customs and Border Protection Border Wait Times (bwt.cbp.gov/api/bwtnew) — a US CBP government work in the public domain. Mirrored as published: hourly snapshot per lane class; status strings are localized by CBP's serving region and passed through verbatim; a null delay means not published, never zero.",
    attribution: "U.S. Customs and Border Protection (Border Wait Times)",
    resell: "ok",
  },
  "data/flight-restrictions-history": {
    license: "VolTradeAI's own record of the FAA's public list of temporary flight restrictions (tfr.faa.gov), compiled from this server's reads of that list every 30 minutes since 2026-11-22. The list is a US FAA government work in the public domain; the record adds only our two read times around each change. Thirty-minute resolution: a notice that appeared and left between two reads is not in the record, and nothing before 2026-11-22 is. Not for flight planning or any operational use.",
    attribution: "Federal Aviation Administration (tfr.faa.gov); record of changes compiled by VolTradeAI",
    resell: "ok",
  },
  "data/fmcsa-oos": {
    license: "FMCSA Out-of-Service Orders (data.transportation.gov dataset p2mt-9ige) — a US DOT/FMCSA government work in the public domain. Mirrored as published: trailing-45-day window of motor-carrier out-of-service orders, status ACTIVE/INACTIVE/PENDING and rescind_date verbatim; an order rescinded after it ages out of the window is not re-observed.",
    attribution: "U.S. DOT Federal Motor Carrier Safety Administration (Out-of-Service Orders)",
    resell: "ok",
  },
  "data/rail-traffic": {
    license: "Surface Transportation Board EP 724 weekly rail service data (7 Class I railroads' own self-reported carloads, 22 commodity categories) — a US government work product in the public domain, attribution requested. Mirrored as archived: per-railroad figures are summed across railroads, so interchanged shipments can be counted by more than one carrier (our sum ran a stable ~1.58x the once-counted FRED/BTS-AAR national carload series, ~1.26x intermodal); this is an activity measure, not a national total.",
    attribution: "U.S. Surface Transportation Board (EP 724 rail service data)",
    resell: "ok",
  },
  "data/dts": {
    license: "U.S. Treasury Fiscal Data — Daily Treasury Statement, Table II (deposits & withdrawals of operating cash) — a US Department of the Treasury government work in the public domain. Mirrored as published ($ millions); no derived fields.",
    attribution: "U.S. Treasury Fiscal Data — Daily Treasury Statement",
    resell: "ok",
  },
  "data/tff": {
    license: "CFTC Traders in Financial Futures (futures-only) via the CFTC Public Reporting Socrata API — a US Commodity Futures Trading Commission government work in the public domain, the financial-futures sibling of the disaggregated data/cot stream above. Mirrored as published (trader-category long/short/spread per market); no derived fields.",
    attribution: "U.S. Commodity Futures Trading Commission (Traders in Financial Futures report)",
    resell: "ok",
  },
  "data/gnss-integrity-signal": {
    license: "Derived from our own aircraft position archive (broadcast-origin ADS-B nic field) — inherits ODbL 1.0 share-alike from adsb.lol like tracks/aircraft above. A SOLD surface of this signal must derive from adsb.lol data alone (server/gnssIntegritySignal.ts's own LICENSE_NOTE), per the MONETIZATION TRIPWIRE — server/providerCompliance.ts enforces adsb.lol stays primary while billing is inactive.",
    attribution: "VolTradeAI datacore over adsb.lol (ODbL 1.0)",
    resell: "share-alike",
  },
  "data/dtcc-swaps": {
    license: "DTCC Security-Based Swap Data Repository (SBSDR) real-time public dissemination, SEC-mandated under Reg SBSR — informational-use terms (server/dtccSwaps.ts's own LICENSE_NOTE), NOT US government work product like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures streams above; each event is submitted by the reporting swap participant, not authored by DTCC or the SEC. Same conditional posture as OCC/Cboe — redistribution of the raw dissemination stream needs separate review, unresolved.",
    attribution: "DTCC SBSDR real-time public dissemination (SEC Reg SBSR)",
    resell: "conditional",
  },
  "data/fleet-utilization": {
    license: "Derived from our own aircraft position archive (broadcast-origin ADS-B) joined against the FAA aircraft registry entity spine — inherits ODbL 1.0 share-alike from adsb.lol like tracks/aircraft and data/gnss-integrity-signal above. GATE 1 (join accuracy) PASSED 2026-07-05 (20/20 stratified hexes matched an independent adsbdb registration exactly). A SOLD surface of this series must derive from adsb.lol data alone (server/providerCompliance.ts), per the MONETIZATION TRIPWIRE — enforced while billing is inactive.",
    attribution: "VolTradeAI datacore over adsb.lol (ODbL 1.0) + FAA Aircraft Registry (registrant identity)",
    resell: "share-alike",
  },
  "data/insider": {
    license: "SEC EDGAR Form 4 (insider transaction) filings — the EDGAR record is public, but each filing (issuer, reporting owner, transaction table) is submitted by the reporting insider/company, NOT authored or computed by the SEC itself like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures streams above; same conditional posture as the issuer-authored earnings-language and manager-submitted 13F-holdings streams. GATE 1 (DATA) PASSED (server/edgarForm4.test.ts — every extracted field hand-checked against filed XML). The buy-clustering SIGNAL hypothesis this parser feeds was GATE 2 KILLED in both directions (datacore/signal_ladder.json, sec_form4_insider_clustering) — this endpoint is RAW as-filed display only, never a predictive claim.",
    attribution: "SEC EDGAR (Form 4) filings, per reporting insider/issuer",
    resell: "conditional",
  },
  "data/attention": {
    license: "Wikimedia pageviews REST API (per-article daily view counts, en.wikipedia, all-access/agent=user) — the counts are computed by the Wikimedia Foundation itself from its own server logs, not user- or issuer-submitted content like the Form 4/13F/earnings-language streams above; verified verbatim at dumps.wikimedia.org/other/pageviews/readme.html: 'All Analytics datasets are available under the Creative Commons CC0 dedication' — same public-domain-equivalent class as the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures streams above, not conditional like the issuer-authored streams.",
    attribution: "Wikimedia pageviews API (Wikimedia Foundation, CC0)",
    resell: "ok",
  },
  "data/wiki-attention-signal": {
    license: "Our own z-score interpretation of the same CC0 Wikimedia pageviews archive as data/attention above — a computed statistic, not a re-licensed third-party product, so the freely-resellable posture carries over unchanged. GATE 2 (SIGNAL) PASSED 2026-09-04 for the trading-volume-elevation channel (small/mid-cap group, Bonferroni-corrected, news-free-controlled — datacore/signal_ladder.json, wikimedia_pageviews_attention, gate2_pass) — THE SECOND gate-2-passed root exposed on this API after data/gnss-integrity-signal. Not tradeable: gate 2 (statistical discrimination), not gate 3 (backtested entry/exit).",
    attribution: "Wikimedia pageviews API (Wikimedia Foundation, CC0) — VolTradeAI z-score interpretation",
    resell: "ok",
  },
  "data/cot": {
    license: "CFTC Commitments of Traders (disaggregated futures-only) — publicreporting.cftc.gov Socrata dataset 72hh-3qpy. The weekly report is compiled and published BY the CFTC itself from clearing-member position filings, a US government work product like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures/attention streams above (server/cftcCot.ts's own header: 'US government work, public domain') — not submitted-content conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams.",
    attribution: "CFTC Commitments of Traders (disaggregated)",
    resell: "ok",
  },
  "data/contracts": {
    license: "USAspending.gov federal contract-award transactions (award types A-D, |Transaction Amount| >= $25,000) — the award/transaction record is compiled and published BY the U.S. Department of the Treasury itself from agency-submitted FPDS actions, a US government work product like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures/attention/cot streams above (server/usaSpending.ts's own header: 'US-government work, free incl. commercial') — not submitted-content conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams.",
    attribution: "USAspending.gov, U.S. Department of the Treasury",
    resell: "ok",
  },
  "data/short-volume": {
    license: "FINRA Reg SHO daily consolidated short-sale volume (CNMS file) — FINRA itself compiles and publishes this file from exchange/TRF/ADF member reporting, free for use with attribution (server/finraShortVolume.ts's own header), NOT US government work product like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures/attention/cot/contracts streams above — same informational-use-terms posture as the OCC/Cboe streams, not submitted-content conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams either.",
    attribution: "FINRA Reg SHO daily short sale volume",
    resell: "conditional",
  },
  "data/methane-plumes": {
    license: "Global Energy Monitor — Methane Emitters Tracker (GMET) satellite plume detections (CarbonMapper/GHGSat-class providers, as catalogued by GEM) joined against GEM's own Oil & Gas Extraction Tracker + Global Coal Mine Tracker for nearest-asset proximity — GEM publishes both source datasets under CC BY 4.0, the same open-attribution class as the CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/Digitraffic-trains streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "Global Energy Monitor — Methane Emitters Tracker + Oil & Gas Extraction Tracker + Global Coal Mine Tracker (CC BY 4.0)",
    resell: "ok",
  },
  "data/coal-terminals": {
    license: "Global Energy Monitor — Global Coal Terminals Tracker (521 port coal-handling terminals worldwide, lifecycle status + terminal type + stated capacity, as catalogued by GEM) — GEM publishes this release under CC BY 4.0, the same open-attribution class as the methane-plumes/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/Digitraffic-trains streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "Global Energy Monitor — Global Coal Terminals Tracker (CC BY 4.0)",
    resell: "ok",
  },
  "data/coal-mine-features": {
    license: "Global Energy Monitor — Coal Mine Boundaries and Methane Sources (mine boundary polygons, ventilation/degasification points, and other catalogued mine infrastructure, as researched and mapped by GEM) — GEM publishes this release under CC BY 4.0, the same open-attribution class as the coal-terminals/methane-plumes/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/Digitraffic-trains streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "Global Energy Monitor — Coal Mine Boundaries and Methane Sources (CC BY 4.0)",
    resell: "ok",
  },
  "data/iron-ore-mines": {
    license: "Global Energy Monitor — Global Iron Ore Mines Tracker (949 iron ore mines worldwide, lifecycle operating status + stated 2022-2024 production + design capacity + reserve/resource tonnage, as catalogued by GEM) — GEM publishes this release under CC BY 4.0, the same open-attribution class as the coal-terminals/coal-mine-features/methane-plumes/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/Digitraffic-trains streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "Global Energy Monitor — Global Iron Ore Mines Tracker (CC BY 4.0)",
    resell: "ok",
  },
  "data/chemicals": {
    license: "Global Energy Monitor — Global Chemicals Inventory (868 chemical plants worldwide, catalogued primary/secondary products + primary feedstock family, as catalogued by GEM) — GEM publishes this release under CC BY 4.0, the same open-attribution class as the coal-terminals/coal-mine-features/iron-ore-mines/methane-plumes/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/Digitraffic-trains streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "Global Energy Monitor — Global Chemicals Inventory (CC BY 4.0)",
    resell: "ok",
  },
  "data/iron-steel-plants": {
    license: "Global Energy Monitor — Global Iron and Steel Tracker (1,293 iron and steel plants worldwide, primary production technology + product category + lifecycle dates, as catalogued by GEM, each plant enriched with its individual furnace units — type/status/capacity/dates — from GEM's companion steel-unit-level release) — GEM publishes this release under CC BY 4.0, the same open-attribution class as the coal-terminals/coal-mine-features/iron-ore-mines/chemicals/methane-plumes/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/Digitraffic-trains streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "Global Energy Monitor — Global Iron and Steel Tracker (CC BY 4.0)",
    resell: "ok",
  },
  "data/lng-shipyards": {
    license: "Global Energy Monitor — Global LNG Carrier Tracker, aggregated by shipbuilding yard (32 yards, 1,125 located carriers, carrier counts by lifecycle status + summed nameplate capacity, as catalogued by GEM) — GEM publishes this release under CC BY 4.0, the same open-attribution class as the coal-terminals/coal-mine-features/iron-ore-mines/chemicals/iron-steel-plants/methane-plumes/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/Digitraffic-trains streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "Global Energy Monitor — Global LNG Carrier Tracker (CC BY 4.0)",
    resell: "ok",
  },
  "data/steel-raw-materials": {
    license: "Global Energy Monitor — Production-Consumption of Met Coal & Iron Ore by Steel Industry (national met-coal/iron-ore mining and pig-iron/DRI production-consumption balance, one row per country, as catalogued by GEM) — GEM publishes this release under CC BY 4.0, the same open-attribution class as the coal-terminals/coal-mine-features/iron-ore-mines/chemicals/iron-steel-plants/lng-shipyards/methane-plumes/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/Digitraffic-trains streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "Global Energy Monitor — Production-Consumption of Met Coal & Iron Ore by Steel Industry (CC BY 4.0)",
    resell: "ok",
  },
  "data/jodi-oil-stocks": {
    license: "JODI (Joint Organisations Data Initiative) World Primary database, TOTCRUDE closing-stock levels — JODI's own terms are free with acknowledgment (JODI data are publicly available for use with attribution), the same open-attribution class as the eu-macro/attention/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC streams above, NOT conditional like the issuer-authored Form 4/13F/earnings-language/DTCC streams or the informational-use-terms OCC/Cboe/FINRA streams.",
    attribution: "JODI (Joint Organisations Data Initiative) World Primary database",
    resell: "ok",
  },
  "data/un-comtrade": {
    license: "UN Comtrade (UN Statistics Division) bilateral goods-trade database, keyless preview tier — the archive's own recorded terms (scripts/un_comtrade_ingest.py, datacore/un_comtrade/bilateral_trade.json) are 'free with citation; bulk redistribution of the raw database needs UN Comtrade permission' — CONDITIONAL like the issuer-authored Form 4/13F/earnings-language/DTCC streams and the informational-use-terms OCC/Cboe/FINRA streams above, NOT freely resellable like the government-work-product or CC0/CC-BY streams (eu-macro/attention/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/jodi/methane-plumes).",
    attribution: "UN Comtrade Database, https://comtrade.un.org",
    resell: "conditional",
  },
  "data/short-interest": {
    license: "FINRA Query API — consolidatedShortInterest (semi-monthly per-symbol short positions, days-to-cover precomputed by FINRA) + thresholdList (daily Reg SHO threshold names, OTC side) — FINRA itself compiles and publishes both files, free with attribution, the same informational-use-terms class as data/short-volume above (server/routes.ts's own /api/data/short-interest route comment: 'free with attribution'), NOT US government work product like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures/attention/cot/contracts/methane-plume/jodi streams above.",
    attribution: "FINRA Query API — consolidated short interest + Reg SHO threshold list",
    resell: "conditional",
  },
  "data/ats-summary": {
    license: "FINRA Query API — weeklySummary + monthlySummary (per-symbol cross-firm ATS/OTC volume leaderboards, *_SMBL rows only) + blocksSummary (per-venue block-trading ranks, FINRA-precomputed) — FINRA itself compiles and publishes all three files, free with attribution, the same informational-use-terms class as data/short-interest/data/short-volume above (server/finraQuery.ts's own header: 'FINRA data, free with attribution'), NOT US government work product like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures/attention/cot/contracts/methane-plume/jodi streams above.",
    attribution: "FINRA Query API — ATS/OTC weekly + monthly summaries + ATS block-trading venue ranks",
    resell: "conditional",
  },
  "signals": {
    license: "VolTradeAI's own catalog of ladder-validated signals (server/signalProducts.ts composed over datacore/signal_ladder.json): the catalog shell — product names, what each measures, the EXACT channel gate 2 validated, gate records, cadence, routes, the five gate definitions — is our own compilation. Each product row carries ITS OWN posture in `license` (copied from this table: today data/gnss-integrity-signal is ODbL 1.0 share-alike, aircraft-archive lineage; data/wiki-attention-signal is CC0 lineage, freely resellable) and its `live.headline` is derived from that row's source. This catalog-level mark is the STRICTEST posture present among the rows, so a consumer who reads only the envelope can never under-restrict a row; the per-row `license` field is authoritative for that row's data. Nothing here is tradeable: every row is gate 2 (statistical discrimination), not gate 3 (backtested entry/exit) — `tradeable: false` on each.",
    attribution: "VolTradeAI signal ladder (datacore/signal_ladder.json) — per-row attribution in each product's `license.attribution`",
    resell: "share-alike",
  },
};

/** What each status means, for the developers page and the OpenAPI file. Every one of them carries `{ error }`. */
export const STATUS_CODES: ReadonlyArray<{ code: number; meaning: string }> = [
  { code: 400, meaning: "A value in the address can't be read, such as a date that does not exist or a word where a number belongs. The error names it." },
  { code: 401, meaning: "The key is missing, wrong or revoked." },
  { code: 403, meaning: "Your internet address (IP) is paused for 15 minutes. This happens by itself after many requests within a few seconds. Space your requests out." },
  { code: 404, meaning: "There is no such address, or nothing on file under the name you asked for." },
  { code: 405, meaning: "The address exists but only answers GET." },
  { code: 429, meaning: "The key's limit is used up. The Retry-After header says how many seconds to wait." },
  { code: 503, meaning: "This source is not ready yet, usually in the first minutes after a restart. Try again after the Retry-After time." },
];

/** What a caller needs to know that no single address says. */
export const API_NOTES = {
  limits: "Limits are per key, over a rolling minute and a rolling 24 hours. Every answer to a valid key carries X-RateLimit-Limit and X-RateLimit-Remaining for the minute, and X-RateLimit-Limit-Day and X-RateLimit-Remaining-Day for the 24 hours.",
  browsers: "Call it from a server or a script. A web page on another site can't read the answers, because they carry no cross-site (CORS) permission.",
} as const;

/** Self-documenting endpoint reference — /developers renders this; gated
 *  items are listed as coming so the docs stay honest about what exists. */
export function apiMeta() {
  return {
    version: "v1",
    auth: "x-api-key header (or ?api_key=). Any free account can make a preview key on /apikeys.",
    endpoints: [
      { path: "/api/v1/tracks/:kind/:id", params: "kind=aircraft|vessels|trains; id=icao24|MMSI|train id; ?hours<=48 (default 24)", example: "/api/v1/tracks/aircraft/a1b2c3?hours=24", desc: "Recent position track from our own archive (recording since 2026-07-03). Each point is t (unix seconds, UTC), la and lo (latitude and longitude in degrees) and, for aircraft, al (altitude in metres; left out on the ground or when it was not sent). Positions are read from midnight UTC of the day before, so between 24 and 48 hours can be reached: `window` gives the stretch this answer covers. At most the newest 500 positions; `truncated` is true when older ones may be missing. For a vessel, positions from another transmitter using the same MMSI are listed apart in `other_transmitters`, and `sanity` says what was left out." },
      { path: "/api/v1/stats/portdwell", params: "-", desc: "Per-port dwell statistics (completed calls, in-port-now, medians, 3x-median anomaly flags) over the 9 imagery-verified port geofences.", preview: "/api/data/portdwell" },
      { path: "/api/v1/stats/shadow", params: "-", desc: "Dark-ship RAW statistics: AIS gap events, identity candidates, STS-zone loitering — counts with honest coverage caveats.", preview: "/api/data/shadowstats" },
      { path: "/api/v1/stats/archive", params: "-", desc: "Archive growth metadata (streams, samples, days recorded).", preview: "/api/data/archive/stats" },
      { path: "/api/v1/replay/window", params: "?layers=aircraft,vessels,trains,fires,alerts,gauges,gnss,tfr,grid,chokepoints (required) · ?bbox=w,s,e,n (required) · ?from=&to= (unix seconds, at most 30 days; omit both for the last 24 h) · ?zoom=0..22 · ?step=60|300|900|3600", desc: "Replay window manifest: for one time window and one view, each layer's existing read (a URL already set to the window and view), the time range our archive actually holds inside the window, and its gaps ('missing' = nothing recorded, 'expired' = past the layer's replay retention), with how many hours/days sit on the server and how many only in cold storage. From archive file listings and the offload ledger only, no file read: a held hour means a file exists for that hour anywhere in the world, not that something passed through the view. Metadata, not data: RAW, no predictive claim.", example: "/api/v1/replay/window?layers=aircraft,vessels&bbox=-180,-90,180,90", preview: "/api/data/replay/window?layers=aircraft,vessels&bbox=-180,-90,180,90" },
      { path: "/api/v1/disruptions", params: "?from=&to= (unix seconds or ISO, together, at most 31 days; omit both for the last 7 days)", desc: "RAW disruption detections over our own archives, each with the observed values, its baseline, the thresholds and the exclusions it passed: gnss_onset (a 2-degree cell whose share of aircraft broadcasting NIC 0 rose past 10% where the same hour was under 2% all week; stale feed hours excluded), strait_drop (a strait day at or under half its 28-day median crossings while receivers still see the strait; until 28 complete days exist the answer says how many are recorded), faa_program (a ground stop or ground delay program the FAA declared; start = our first capture, end only as published). Not a signal, not a verdict on cause.", preview: "/api/data/disruptions" },
      { path: "/api/v1/graph", params: "?entity=<ticker|MMSI|CIK|facility id>&hops<=3 (omit entity for counts-only)", desc: "Everything Graph v1 — Form 4 insiders, entity_map operator->ticker, and AIS port-call edges, joined into one node/edge graph. RAW (asserts filed relationships with provenance; no predictive claim).", preview: "/api/data/graph" },
      { path: "/api/v1/stats/plant-operations", params: "-", desc: "Per-facility power-plant utilization ground truth (sum grossLoad MWh, sum operating hours) from EPA's own unit-level CEMS reporting, TX pilot scope, quarterly cadence. RAW, no predictive claim — public-domain US federal data, resell ok.", preview: "/api/data/plant-operations" },
      { path: "/api/v1/stats/secftd", params: "-", desc: "SEC CNS fails-to-deliver leaderboard: newest settlement date's top fail balances (>=100k share floor, stated). A level, not a daily flow, published on a 2.5-4.5 week SEC lag. RAW, no predictive claim — public-domain US federal data, resell ok.", preview: "/api/data/ftd" },
      { path: "/api/v1/stats/midas", params: "-", desc: "SEC MIDAS individual-security market-structure metrics: cross-sectional lit/hidden/odd-lot/cancel data per (date, ticker), quarterly files with a multi-quarter publish lag. Rank scale differs by kind (Stock deciles 1-10, ETF quartiles 1-4, never comparable). RAW, no predictive claim — public-domain US federal data, resell ok. A candidate HFT-colonization filter; gate-2 signal testing not yet attempted (see research/open_questions.md).", preview: "/api/data/microstructure" },
      { path: "/api/v1/stats/occ-volume", params: "-", desc: "OCC daily cleared options volume, top underlyings by customer/market-maker put-call split (qty counts each clearing side; totals halved). GATE 1 (DATA) PASSED 2026-08-03 (0 diff vs. OCC's own published June-2026 monthly total across 21 trading days). GATE 2 (SIGNAL) on the customer call/put-skew hypothesis was KILLED 2026-08-03/08-05 (the pre-registered direction reversed and a reversed-direction offshoot also failed disjoint out-of-sample replication) — not a validated trading signal. RAW display + archive only, no predictive claim. OCC informational-use terms, not government work product — conditional resell, see license_marks.", preview: "/api/data/occ-volume" },
      { path: "/api/v1/data/earnings-language", params: "-", desc: "Most-recent SEC 8-K Item 2.02 (earnings-results) filings: as-filed Exhibit 99 press-release text, resolved ticker, filing/acceptance timestamps (lookahead-free). RAW as-filed display, no predictive claim — gate-2 (does guidance-language tone predict forward returns) has only an encouraging but INCOMPLETE preliminary pilot (research/open_questions.md). Exhibit text is issuer-authored, not government work product — conditional resell, see license_marks.", preview: "/api/data/earnings-language" },
      { path: "/api/v1/data/earnings-language-history", params: "?days<=90 (default 30) | ?from=YYYY-MM-DD&to=YYYY-MM-DD (UTC archive days, back to 2026-07-04) · ?limit<=500 · ?text=0 omits exhibit text", desc: "Accumulated SEC 8-K Item 2.02 filing archive (recording since 2026-07-04) merged with the latest poll — the multi-day companion to /api/v1/data/earnings-language above, which mirrors only the newest poll cache. PAGED BY WHOLE ARCHIVE DAYS: a page holds at most `limit` filings (default 500; the newest day is always returned whole), `covered` names the days actually read, `truncated` is true when older days in the window were not, and `next` is the query string that continues the walk — so a season can be read in pages with no gaps or duplicates, and a page never presents fewer days than it claims. Same filing shape, same GATE 1 PASS / GATE 2 INCOMPLETE-pilot status, and the same conditional-resell posture as data/earnings-language (not a separate root, not a separate license).", preview: "/api/data/earnings-language/history" },
      { path: "/api/v1/data/appstore-rankings", params: "-", desc: "Daily App Store chart rank + rating counts for a 16-app hand-verified consumer watchlist (US/GB/CA storefronts, top-free/top-grossing). RAW display, no predictive claim — GATE 2 (vs company-reported metrics) needs ~90 days of history, not attempted before ~2026-10-30 (research/open_questions.md NEW DATA ROOTS #3). Android excluded (ToS-blocked); rank:null means outside the top 100 that day, never fabricated. Conditional resell, see license_marks.", preview: "/api/data/appstore-rankings" },
      { path: "/api/v1/data/appstore-rankings-history", params: "?days<=90 (default 30), ?ticker=TICKER (optional)", desc: "Accumulated App Store rank/rating archive — the multi-day companion to /api/v1/data/appstore-rankings above, which mirrors only the latest poll cache. No ticker: the watchlist-wide daily trend (ranked_slots/total_slots is the day's own fetched-row ratio, never a hardcoded denominator). ?ticker=TICKER: that app's own rank+rating series read directly from the day-archive. Same GATE 1 PASS / GATE 2 NOT-ATTEMPTED status and the same conditional-resell posture as data/appstore-rankings (not a separate root, not a separate license).", preview: "/api/data/appstore-rankings/history" },
      { path: "/api/v1/data/github-activity", params: "-", desc: "Weekly merged-PR + commit + unique-actor counts for a 15-org hand-verified develop-in-public engineering watchlist (small-cap devtools through large-cap controls). RAW display, no predictive claim — GATE 2 (does public commit/PR velocity lead or confirm market-priced trends) has NOT been attempted; the module's own sober prior expects real structure for at most a third of the panel. mergedPRs excludes bot-app PRs; commits is unfiltered; uniqueActorsSample is bot-filtered but capped at a 100-item page (actorSampleCapped:true undercounts). Conditional resell, see license_marks.", preview: "/api/data/github-activity" },
      { path: "/api/v1/data/github-activity-history", params: "?weeks<=90 (default 26), ?ticker=TICKER (optional)", desc: "Accumulated GitHub org activity archive — the multi-week companion to /api/v1/data/github-activity above, which mirrors only the latest poll cache. No ticker: the watchlist-wide per-week trend (orgs_reporting + summed merged-PR/commit totals, a total is null when an org has no figure for that week). ?ticker=TICKER: that org's own weekly series, read from a full archive scan (records for a given week can land in any day's file under this root's poll design, unlike the daily-file archivers). Same GATE 1 PASS / GATE 2 NOT-ATTEMPTED status and the same conditional-resell posture as data/github-activity (not a separate root, not a separate license).", preview: "/api/data/github-activity/history" },
      { path: "/api/v1/data/crop-conditions", params: "-", desc: "Most-recent week's USDA NASS national weekly condition ratings (5 classes via short_desc) for corn + soybeans, Monday releases in season. GATE 1 (DATA) PASSED 2026-08-04 (0pp difference vs. USDA's own published Crop Progress bulletin) — condition-DELTA signals stay gate-2-locked (research/open_questions.md), this endpoint mirrors the validated raw levels only. Requires the server's NASS_API_KEY to be configured; returns 503 if not. Public-domain US federal data, freely resellable.", preview: "/api/data/crop-conditions" },
      { path: "/api/v1/data/crop-conditions-history", params: "?weeks<=104 (default 52), ?commodity=CORN|SOYBEANS (optional)", desc: "Accumulated USDA NASS crop-condition archive — the multi-week companion to /api/v1/data/crop-conditions above, which mirrors only the latest poll cache. No commodity: both CORN and SOYBEANS pivoted to {class: pct} per week, the shape a condition-DELTA gate-2 test (week-over-week change vs forward grain futures returns) needs directly. ?commodity=CORN|SOYBEANS: that commodity's own raw weekly rows (all 5 classes), read from a full archive scan (a given week's row can land in any day's file, since the underlying QuickStats call requests the whole season on every poll). Same GATE 1 PASS / GATE 2 NOT-ATTEMPTED status and the same public-domain-resell posture as data/crop-conditions (not a separate root, not a separate license); also requires NASS_API_KEY, returns 503 if not configured.", preview: "/api/data/crop-conditions/history" },
      { path: "/api/v1/stats/vix-term-structure", params: "-", desc: "Cboe VIX1D/VIX9D/VIX/VIX3M/VIX6M/VVIX daily close term structure plus two derived ratios (vix/vix3m contango-vs-backwardation, vix9d/vix front-end stress), latest day + a 30-day recent window. GATE 1 (DATA) PASSED 2026-08-07 (exact match vs. FRED's independent VIXCLS series for 3/3 spot-checked dates) — RAW/regime-feature framing only, no predictive claim; gate-2 signal testing not attempted. Cboe informational-use terms, not government work product — conditional resell, see license_marks.", preview: "/api/data/vix-term-structure" },
      { path: "/api/v1/stats/nrc-reactor-status", params: "-", desc: "Daily percent-of-rated-thermal-power per operating NRC reactor unit (unit granularity), plus a per-plant join (units grouped onto the WRI/HIFLD registry's lat/lon, mean power bucketed into full/reduced/outage/unknown) for the newest reporting day. GATE 1 (DATA) PASSED 2026-08-04 (registry-match check, see scripts/nrc_gate1_registry_match.ts). RAW display only — outage-adjacent SIGNAL hypothesis stays gate-2-locked (research/open_questions.md POWER-PLANT SIGNAL HYPOTHESES). Public-domain US federal data, freely resellable.", preview: "/api/data/nrc-reactor-status" },
      { path: "/api/v1/data/13f-holdings", params: "-", desc: "Most-recent SEC EDGAR 13F-HR institutional holdings filings: manager identity, filing period, and the FULL as-filed holdings table (issuer, CUSIP, shares, value, discretion) for focused managers holding <=250 positions — mega-managers over that cap return a summary-only record (holdingsOmitted=true) instead of an index-hugging wall of rows, the same hypothesis-driven FOCUSED_MAX_HOLDINGS cap the archive itself applies. Unlike the /data map's top-25-by-value UI display trim, this endpoint returns every stored position for a focused filing. RAW as-filed display, no predictive claim — GATE 2 (new small-cap position clustering vs 60-90d forward returns; the 45-day filing lag is modeled honestly, holdings are stale when public) NOT attempted. Filings are submitted by the reporting manager, not government-authored — conditional resell, see license_marks.", preview: "/api/data/filings13f" },
      { path: "/api/v1/data/13f-holdings-history", params: "?days<=120 (default 30) | ?from=YYYY-MM-DD&to=YYYY-MM-DD (UTC archive days, back to 2026-07-05) | ?filed_from=YYYY-MM-DD&filed_to=YYYY-MM-DD (days filed) · ?limit<=500 (default 500)", desc: "Accumulated SEC EDGAR 13F-HR filing archive merged with the latest poll — the multi-day companion to /api/v1/data/13f-holdings above, which mirrors only the newest poll cache. Paged by WHOLE archive days (since 2026-11-12): `covered` names the days actually read, `truncated` says whether older days in the window were left out, `next` is the query that continues the walk — in the quarterly season a 500-filing page spans a day or two, and the page says so. To ask what was FILED in a range of days, send filed_from/filed_to: on a deadline day the 15-minute poll archives a fraction of the filings (27% of 2026-11-16, measured) and the rest are recovered on later nights and stored under the night they were recovered, so an archive-day window does not hold them under their own day; a filed-day page lists each filed day with EDGAR's own index count (`edgar_index`) and whether the archive holds every one (`complete`; null means the day has not been checked and is the poll's sample). A filed day is returned whole, so a deadline day (1,712 filings on 2026-11-16) exceeds `limit` when it is the first day in a page. Holdings tables are kept at their FULL as-filed size (up to FOCUSED_MAX_HOLDINGS=250), the same 'not the RAW route's 25-row UI trim' decision the base mirror makes, so the two endpoints never disagree on a filing's holdings count. Same GATE 1 PASS / GATE 2 NOT-ATTEMPTED status and the same conditional-resell posture as data/13f-holdings (not a separate root, not a separate license). 120-day cap matches the RAW /api/data/filings13f/history route's own bound — wider than this sweep's other /history companions, since 13F's quarterly cadence means a 90-day window can miss a manager's only filing.", preview: "/api/data/filings13f/history" },
      { path: "/api/v1/stats/eu-macro", params: "-", desc: "European macro regime cluster: ECB EUR/USD reference rate + €STR + weekly Eurosystem balance-sheet total, Eurostat EA20 industrial production, and the 10Y Bund yield (Deutsche Bundesbank) — 5 curated series, each with latest/prev values and a recent history window. REGIME INPUT feed (same framing as the FRED macro cluster) — never a direct trading signal, gate-2 signal testing not attempted. Keyless (all three sources free with attribution). Commercial reuse permitted with attribution, verified verbatim from each source's own reuse-policy document — public-domain-equivalent resell, see license_marks.", preview: "/api/data/eu-macro" },
      { path: "/api/v1/stats/fred-macro", params: "-", desc: "FRED macro regime cluster: 28 Fed/US-government-produced rates-curve, financial-stress, labor, inflation, activity, and money/liquidity series (3-month through 30-year Treasury yields, Fed Funds, SOFR, jobless claims, CPI, industrial production, M2, Fed balance sheet, WTI, trade-weighted dollar, and more), each with latest/prev values and a recent history window. REGIME INPUT feed (same framing as the eu-macro cluster) — never a direct trading signal, gate-2 signal testing not attempted. 3 third-party-copyrighted series (CBOE VIX, ICE BofA HY OAS, UMich Consumer Sentiment) are archived for internal regime use only and are EXCLUDED from this payload. Requires the server's FRED_API_KEY to be configured; returns 503 if not. Public-domain US federal/Fed data, freely resellable.", preview: "/api/data/macro" },
      { path: "/api/v1/data/bank-failures", params: "-", desc: "Most-recent US bank failures/assistance events from the FDIC's own failures endpoint (institution, cert, fail date, city/state, charter class, assets/deposits at failure in $ thousands, estimated DIF loss). GATE 1 (DATA) PASSED 2026-08-18 (3/4 sampled failures exact-matched an independent FDIC Call Report AND the FDIC's own press-release figures; the 4th's discrepancy was traced to the FDIC financials index lagging its own failures record for the single most-recent event, not a parsing defect — research/experiments.md 2026-08-18 entry). RAW display only — the deposit-flight-leads-KRE SIGNAL hypothesis stays gate-2-locked (blocked on both live market-return data and the still-unbuilt ticker/entity-graph join for mostly-private regional banks). cost_k is null until the FDIC estimates it, never coerced to zero. Public-domain US federal data, freely resellable.", preview: "/api/data/bank-failures" },
      { path: "/api/v1/data/clinical-trials", params: "-", desc: "ClinicalTrials.gov industry-sponsored Phase 2/3 CHANGE events from the last 14 days, recorded by diffing our own daily registry snapshots (the registry itself serves only the current value): primary-completion-date shifts (shiftDays, + = delayed), status changes, new registrations, and window entries/exits, with NCT id, sponsor, phase, conditions and enrollment. ticker/cik are set only where the sponsor's exact normalized name matches an SEC filer in a pharma/biotech SIC sector (current-day snapshot join, identity only; ~22% of events) and are null otherwise. coarse=true marks month-only dates. RAW display — the date-delay-predicts-underperformance SIGNAL hypothesis is pre-registered and gate-2-locked (needs >= 52 weeks of accumulation; archive started 2026-10-19). US-government public domain, freely resellable with attribution.", preview: "/api/data/clinical-trials" },
      { path: "/api/v1/data/fda-events", params: "-", desc: "FDA binary-event calendar, two kinds in one list: t=approval (openFDA drugsfda approvals as published — backward-looking confirmation: application number, sponsor, brand, approval status date) and t=adcom (Federal Register FDA advisory-committee meeting NOTICES — forward-looking catalysts: committee, notice title carrying sponsor/BLA/drug, meeting date, publication date, evidence url). adcom dateConf is parsed or unparsed — an unparsed meeting date is null-safe text extraction that failed, never a guess. NO PDUFA target dates: FDA is legally barred from confirming pending applications (21 CFR 314.430), so absence of a date is not absence of a catalyst. RAW display — the biotech-options-IV-ramps-into-catalysts SIGNAL hypothesis has NOT been gate-2 tested. No ticker join (sponsor names are as filed). US-government public domain, freely resellable with attribution.", preview: "/api/data/fda-events" },
      { path: "/api/v1/data/treasury-auctions", params: "-", desc: "US Treasury auction RESULTS from the last 30 days (bills, notes, bonds, TIPS, FRNs, CMBs) from TreasuryDirect's own auction web service: CUSIP, auction/issue/maturity dates, type and term, reopening flag, bid-to-cover, high yield or discount rate, average/median rate, total and competitive accepted, and the primary-dealer / direct / indirect tendered-vs-accepted split. dealer_take (primary-dealer accepted / competitive accepted) is DERIVED from those published columns. Results only: no tail metric (needs when-issued quotes, which are paid data) and no forward auction calendar. RAW display — the dealer-take / bid-to-cover-predicts-rates SIGNAL hypothesis has NOT been gate-2 tested. US-government public domain, freely resellable with attribution.", preview: "/api/data/treasury-auctions" },
      { path: "/api/v1/data/gnss-integrity-signal", params: "-", desc: "Per-altitude-band GNSS position-integrity degradation over the Baltic corridor (Gdańsk to Gotland), from our own broadcast-origin ADS-B archive: one-tailed exact binomial test per band, candidate region's nic==0 (zero containment) rate vs. a control region's own observed rate as the null, at p<0.01. THE FIRST GATE 2 (SIGNAL)-PASSED root exposed on this API (datacore/signal_ladder.json, gnss_integrity_adsb, gate2_pass, found in two runs in August 2026). GATE 1 is PARTIAL — DTU Space's Bornholm RF station independently corroborates the phenomenon/region, not this exact sample's specific dates. Not tradeable: this is gate 2 (statistical discrimination), not gate 3 (backtested entry/exit) — no position sizing or trading decision is made from it. Aircraft-archive-derived, ODbL share-alike lineage — see license_marks.", preview: "/api/data/gnss-integrity-signal" },
      { path: "/api/v1/data/dtcc-swaps", params: "-", desc: "DTCC SBSDR equity total-return-swap dissemination events on US-CUSIP/ISIN underliers only (volume-budget scope decision, 2026-08-22): file/source date, today's US-underlier row count, new rows archived, total archived, and the largest-notional events from the source file's most recent published day (dissemination id, action type, event/effective timestamps, notional amount + currency, underlier id/source/name; a notional at or above the source's dissemination cap is its floor with notional_capped true; the list ranks US-dollar notionals only and notional_mix counts what it leaves out; events archived before 2026-11-27 hold null for a capped notional, and cap_marks counts the vendor days whose capped events are on record by dissemination id, the days still to be read again, and the days that left the vendor before the mark was read). GATE 1 (DATA) PASSED 2026-08-22 (two independent checksum standards, ISO 6166 ISIN and CUSIP Global Services mod-10, both >=99.998% on the live file — scripts/dtcc_swaps_gate1.ts). RAW display only — the fresh-large-notional-clustering SIGNAL hypothesis stays gate-2-locked: its test is pre-registered (2026-11-25) and has not been run. top_rows is the current poll cycle's ranking, not a running archive-wide one. Not US-government work product — conditional resell, see license_marks.", preview: "/api/data/dtcc-swaps" },
      { path: "/api/v1/data/fleet-utilization", params: "?top<=200 (default 50)", desc: "Corporate/LLC fleet utilization: per-owner weekly flight counts and airborne hours, sessionized from our own aircraft position archive and joined against the FAA registry entity spine (owners with <2 airframes excluded). GATE 1 (join accuracy) PASSED 2026-07-05 (20/20 stratified hexes matched an independent adsbdb registration exactly) — GATE 2 (utilization x earnings surprise) NOT attempted, this is descriptive, not a trading signal. Owners are FAA REGISTRANTS, not necessarily beneficial owners (trustee/leasing shells hide the real operator); airborne hours are LOWER BOUNDS under adaptive archive sampling; weeks without archive coverage are absent, not zero. `coverage` carries the archive-wide coverage index per week and its breaks (one at 2026-11-16, a feed-chain change) — weeks either side of a break do not compare. Aircraft-archive-derived, ODbL share-alike lineage — see license_marks.", preview: "/api/data/fleet-utilization" },
      { path: "/api/v1/data/insider", params: "-", desc: "Most-recent SEC EDGAR Form 4 (insider transaction) filings: issuer, reporting owner (director/officer/10%-owner flags), and the full derivative/non-derivative transaction table (transaction code, shares, price, shares owned after) — RAW as-filed display, no predictive claim. GATE 1 (DATA) PASSED (server/edgarForm4.test.ts). The buy-clustering SIGNAL hypothesis this parser feeds was GATE 2 KILLED in both directions (research/open_questions.md; datacore/signal_ladder.json sec_form4_insider_clustering) — filings are submitted by the reporting insider/issuer, not government-authored, conditional resell, see license_marks.", preview: "/api/data/insider" },
      { path: "/api/v1/data/insider-history", params: "?days<=90 (default 30) | ?from=YYYY-MM-DD&to=YYYY-MM-DD (UTC archive days, back to 2026-07-04) | ?filed_from=YYYY-MM-DD&filed_to=YYYY-MM-DD (days filed) · ?limit<=2000 (default 2000)", desc: "Accumulated SEC EDGAR Form 4 filing archive (recording since 2026-07-04) merged with the latest poll — the multi-day companion to /api/v1/data/insider above, which mirrors only the newest poll cache. Paged by WHOLE archive days (since 2026-11-12): `covered` names the days actually read, `truncated` says whether older days in the window were left out, `next` is the query that continues the walk — a 2,000-filing page is never presented as 90 days. `filed_from`/`filed_to` (since 2026-11-17) window by the day a filing was FILED instead, paged by whole filed days: a filing the poll missed is recovered later by a nightly pass and stored under the night it was recovered, so only the filed-day window answers \"what was filed in these days\"; each filed day is listed with EDGAR's own index count and whether the archive holds all of it (`filed_days[].edgar_index`, `.complete`; null = that day is still the poll's sample). `window_by` says which window a page used. Same filing shape, same GATE 1 PASS / GATE 2 KILL status, and the same conditional-resell posture as data/insider (not a separate root, not a separate license).", preview: "/api/data/insider/history" },
      { path: "/api/v1/data/attention", params: "-", desc: "Daily Wikimedia pageviews for a curated 23-ticker company-article seed (en.wikipedia, all-access/agent=user) — RAW daily view counts, an attention PROXY, no spike/z-score claim until the archive holds trailing history and gate 2 runs. GATE 1 (DATA) PASSED 2026-08-18 (11/11 hand-checked tickers show pageviews peaking above trailing baseline in the [8-K Item 2.02 filing date, +1] window; a redirect-stub undercount affecting 3 seed pairs was found and fixed the same session). GATE 2 (does an attention spike lead volume/volatility 1-5d) NOT attempted. Computed by the Wikimedia Foundation from its own server logs, CC0 — freely resellable, see license_marks.", preview: "/api/data/attention" },
      { path: "/api/v1/data/attention-history", params: "?days<=90 (default 30), ?ticker=TICKER (optional)", desc: "Accumulated Wikimedia pageviews archive — the multi-day companion to /api/v1/data/attention above, which mirrors only the newest poll cache. No ticker: the seed-total daily pageview trend log. ?ticker=TICKER: that ticker's own pageview series read directly from the day-archive. Same GATE 1 PASS / GATE 2 NOT-ATTEMPTED status and the same freely-resellable posture as data/attention (not a separate root, not a separate license).", preview: "/api/data/attention/history" },
      { path: "/api/v1/data/wiki-attention-signal", params: "-", desc: "Live per-ticker pageview z-score board (23-ticker seed) plus the frozen result table of the validated study behind it: a pageview attention spike (z>=2.0 vs a trailing up-to-90-day baseline) on a small/mid-cap ticker's article is followed by elevated forward trading volume, net of a same-day-or-prior-day SEC 8-K (Bonferroni-corrected across a 10-cell family, alpha=0.005). THE SECOND GATE 2 (SIGNAL)-PASSED root exposed on this API after data/gnss-integrity-signal (datacore/signal_ladder.json, wikimedia_pageviews_attention, gate2_pass, 2026-09-04). This board does NOT re-check today's flagged spikes against EDGAR live — a shown spike could be news-driven; see the response's own caveats[]. No volatility or directional-price claim (the study found none). Not tradeable: gate 2 (statistical discrimination), not gate 3 (backtested entry/exit) — no position sizing or trading decision is made from it. GATE 3 (long-only buy-spike-close/sell-at-h close, h in {1,3,5}) was ATTEMPTED 2026-09-05 and NOT PASSED (no cost-net, base-rate-beating edge at any horizon across four independent partial-coverage draws) — see signal_ladder.json. Same freely-resellable CC0 lineage as data/attention above.", preview: "/api/data/wiki-attention-signal" },
      { path: "/api/v1/data/border-waits", params: "-", desc: "CBP land-border wait times, latest hourly snapshot flattened per crossing and lane class (commercial standard, commercial FAST, passenger standard): delay minutes, lanes open, status as published (localized by CBP's serving region, verbatim), joinable on port_number. The road leg of physical-economy freight flow. RAW display + archive only: the freight-crossing-delay hypothesis is gate-locked and has NOT been gate-2 tested, so no predictive claim. US government work product, public domain, freely resellable.", preview: "/api/data/border-waits" },
      { path: "/api/v1/data/fmcsa-oos", params: "-", desc: "FMCSA motor-carrier out-of-service orders, trailing 45-day window, polled every 6h: per order the status (ACTIVE/INACTIVE/PENDING) and rescind_date as published. Hits mostly small non-public carriers (e.g. new entrants failing their first safety audit). RAW display + archive only: the aggregate-order-volume vs trucking-returns hypothesis is NOT gate-2 tested, so no predictive claim. US government work product, public domain, freely resellable.", preview: "/api/data/fmcsa-oos" },
      { path: "/api/v1/data/rail-traffic", params: "-", desc: "Class I railroad weekly carloads (BNSF, CN, CPKC, CSX, KCS, NS, UP; STB EP 724), newest archived week summed system-wide: per commodity category (22, intermodal split out) the latest week, prior week and week-over-week delta, and per railroad the latest-week total. GATE 1 (DATA) PASSED 2026-09-27 (reconciles to FRED/BTS-AAR national carload and intermodal series within a stable offset, cv ~0.10). GATE 2 REJECTED 2026-09-28: a pre-registered intermodal-growth-extreme vs IYT 5-day test found the wrong sign and no significance (p=0.43, 0 of 16 comparisons cleared Bonferroni). RAW self-reported levels only, no predictive claim. Per-railroad sums double-count interchange: an activity measure, not a national total. US government work product, public domain, freely resellable.", preview: "/api/data/rail-traffic" },
      { path: "/api/v1/data/dts", params: "-", desc: "US Treasury Daily Statement, deposits and withdrawals of operating cash (Table II), newest business day: per transaction category (withheld income/employment taxes, corporate taxes, FUTA, Medicare, SNAP, etc.) the today / month-to-date / fiscal-year-to-date amount in $ millions as published, ~1-2 business-day lag. RAW display + archive only: the withheld-tax payroll-nowcast hypothesis is gate-locked and has NOT been gate-2 tested, so no predictive claim. US government work product, public domain, freely resellable.", preview: "/api/data/dts" },
      { path: "/api/v1/data/tff", params: "-", desc: "CFTC Traders in Financial Futures, futures-only: weekly positioning by trader category (dealer/intermediary, asset manager, leveraged money, other reportable — long/short/spread, plus non-reportable) for every reported financial-futures market (equity index, rates, FX class), Tuesday as-of/Friday-publish, newest week only. GATE 1 (DATA) PASSED (each row reconciles to CFTC's own accounting identities: trader categories + spreads sum to total reportable, reportable + non-reportable to open interest). GATE 2 KILLED 2026-08-03: the pre-registered 'leveraged-money extremes mean-revert' hypothesis was REJECTED across 7 ETF/futures pairs (the Bonferroni survivors, e.g. TLT, are the wrong sign for mean-reversion). RAW display + archive only, no predictive claim. US government work product, public domain, freely resellable.", preview: "/api/data/tff" },
      { path: "/api/v1/data/cot", params: "-", desc: "CFTC Commitments of Traders, disaggregated futures-only: weekly positioning by trader category (producer/merchant, swap, managed-money, other-reportable — long/short/spread) for every reported contract market, Tuesday as-of/Friday-publish. GATE 1 (DATA) PASSED 2026-07-05 (0 rejections across a 156-week backfill, 7 symbols). GATE 2 (managed-money positioning-extreme mean-reversion) has already run a first-pass screen: GLD/CORN/SPY/QQQ/TLT/SLV were KILLED; only USO shows a marginal effect (p=0.0355) that fails the multi-comparison Bonferroni bar and was explicitly NOT promoted to logic gate 3. RAW display + archive only, no predictive claim. US government work product, public domain, freely resellable.", preview: "/api/data/cot" },
      { path: "/api/v1/data/cot-history", params: "?weeks<=90 (default 26); ?code=<contract code> for one market's series over those weeks; or ?q=<name/code substring> to search markets", desc: "Accumulated CFTC Commitments of Traders weekly archive — the multi-week companion to /api/v1/data/cot above, which mirrors only the newest poll. Default mode returns seed-wide total open interest + market count per archived week; ?code= returns one market's managed-money net-positioning series; ?q= searches markets by name/code against the newest archived week. Same filing shape, same GATE 1 PASS / GATE 2 first-pass-screen KILL status, and the same freely-resellable posture as data/cot (not a separate root, not a separate license).", preview: "/api/data/cot/history" },
      { path: "/api/v1/data/contracts", params: "-", desc: "Most-recent USAspending.gov federal contract-award transactions (award types A-D, |Transaction Amount| >= $25,000), the 500 largest by size: `total` is how many are held, `returned` how many are listed. Each row carries a precision-first ticker match — persistent UEI cache -> exact SEC company-name match -> award-detail FPDS parent, never fuzzy; unmatched rows return tkr:null and must be skipped, never guessed. GATE 1 (recipient->ticker matcher) PASSED 2026-07-24. GATE 2 (large award/market-cap ratio predicts better forward returns for small caps) was REJECTED 2026-08-15 (adequately powered at 5d, n=50 high_ratio/n=43 low_ratio, no positive separation at any horizon; the one nominally-interesting result was WRONG-SIGNED and fails the multi-comparison Bonferroni bar) — RAW as-seen display only, no predictive claim. action_date is the contract's signature date, not an event date; rt (as-seen date) is the only honest event date, and DoD/USACE awards publish roughly 90 days late. Public-domain US federal data, freely resellable.", preview: "/api/data/contracts" },
      { path: "/api/v1/data/short-volume", params: "-", desc: "FINRA Reg SHO daily consolidated (CNMS) short-sale volume: market-wide aggregate short ratio plus a top-ratio list of symbols clearing a stated total-volume floor. This is short-marked EXECUTION volume (a flow proxy), NOT short interest — the distinction matters and is stated on every response. GATE 1 (DATA) PASSED 2026-07-05. GATE 2 (short-ratio extremes predict reversals) FIRST-PASS RUN 2026-08-06 FAILED the pre-registered composite bar (ordering); a PRE-REGISTERED FOLLOW-UP RETEST 2026-08-15 against an unbiased population baseline also failed to clear significance (t=1.303 vs crit=2.131) — two consecutive fails on the same window, VERDICT FAIL/INCONCLUSIVE, not killed (same window twice, not a disjoint out-of-sample replication or sign reversal). RAW display only, no predictive claim. FINRA informational-use terms, not government work product — conditional resell, see license_marks.", preview: "/api/data/short-volume" },
      { path: "/api/v1/data/short-volume-history", params: "?days<=90 (default 30), ?symbol=TICKER (optional)", desc: "Accumulated FINRA Reg SHO short-volume history — the multi-day companion to /api/v1/data/short-volume above, which mirrors only the latest poll cache. No symbol: the small market-wide agg_short_ratio trend log (accumulating since 2026-07-06). ?symbol=TICKER: that ticker's daily short/total-volume ratio series, read directly from the day-archive, for at most the 90 newest trading days. Same GATE 1 PASS / GATE 2 FAIL-INCONCLUSIVE status and the same conditional-resell posture as data/short-volume (not a separate root, not a separate license).", preview: "/api/data/short-volume/history" },
      { path: "/api/v1/data/short-interest", params: "-", desc: "FINRA Query API consolidated short interest (semi-monthly per-symbol SETTLEMENT POSITIONS, days-to-cover precomputed by FINRA) + Reg SHO threshold list (daily, OTC side). Distinct from /api/v1/data/short-volume, which is daily short-marked EXECUTION flow — the two are never conflated in the response. RAW display only, no predictive claim, no GATE 2 test attempted yet. Leaderboards floor ADV/position/previous-position to keep near-zero-base percent-change artifacts out (stated in payload). FINRA informational-use terms, not government work product — conditional resell, see license_marks.", preview: "/api/data/short-interest" },
      { path: "/api/v1/data/ats-summary", params: "-", desc: "FINRA Query API ATS venue summaries: weekly + monthly per-symbol cross-firm ATS/OTC volume leaderboards (*_SMBL rows only — mixing in the *_SMBL_FIRM/*_FIRM rows in the same partition would double- or under-count volume, so those are excluded; tiers_covered states exactly which tiers fed each reading) plus monthly per-venue ATS block-trading ranks (FINRA-precomputed). A different FINRA Query API dataset from /api/v1/data/short-interest above (venue/execution composition, not settlement positions) — never conflated in the response. RAW display only, no predictive claim, no GATE 2 test attempted yet (settlement-stress composite hypothesis stays gate-locked, research/open_questions.md). FINRA informational-use terms, not government work product — conditional resell, see license_marks.", preview: "/api/data/ats-summary" },
      { path: "/api/v1/data/methane-plumes", params: "-", desc: "Global Energy Monitor Methane Emitters Tracker (GMET): dated satellite methane-plume detections (CarbonMapper/GHGSat-class providers, as catalogued by GEM), each joined to its nearest catalogued GEM oil/gas-extraction or coal-mine asset within a stated match radius (or null when nothing catalogued is that close). GATE 1 (plume detection itself) is calibrated upstream by GEM/CarbonMapper/GHGSat and effectively trivial to inherit. GATE 2(a) (the proximity join) and 2(b) (per-asset repeat-detection rate) are SHIPPED. GATE 2(c) (same-universe base rate) was RUN against real data: FAIL at all 3 horizons (5/20/60d) — but on only N=32 events across 8 resolvable tickers, one of which (an unrelated bankruptcy-recovery story) dominates 74-83% of the result, so this is a DATA-AVAILABILITY-LIMITED fail, not a clean kill. GATE 2(d) (matching operators' own disclosed emissions) is CURRENTLY UNSOURCED, not attempted. nearestAsset is a GEOMETRIC PROXIMITY FACT, not a confirmed or claimed emissions attribution — RAW display only, no predictive claim. GEM publishes both source datasets under CC BY 4.0, freely resellable with attribution.", preview: "/api/data/methane-plumes" },
      { path: "/api/v1/data/coal-terminals", params: "-", desc: "Global Energy Monitor Global Coal Terminals Tracker: 521 port coal-handling terminals worldwide, each carrying a lifecycle status (Operating/Construction/Proposed/Shelved/Mothballed/Retired/Cancelled), a classified terminal-role bucket (exports/imports/domestic/mixed/unstated, derived from GEM's free-text Terminal Type column without inferring any role the source string does not state), stated capacity (Mt), owner, and parent port. RAW catalogued reference data — no throughput, activity, or output claim; not wired into any ladder gate (global_energy_monitor is a raw_only root, datacore/signal_ladder.json). GEM publishes this release under CC BY 4.0, freely resellable with attribution.", preview: "/api/data/coal-terminals" },
      { path: "/api/v1/data/coal-mine-features", params: "-", desc: "Global Energy Monitor Coal Mine Boundaries and Methane Sources: catalogued mine boundary polygons, ventilation/degasification points, and other mapped mine infrastructure, each carrying GEM's own per-feature id, mine name/id, owners, parent company, country, coal grade, and GEM wiki link where stated. RAW catalogued geometry — locations/geometry as catalogued, no activity, output, or emissions claim; not wired into any ladder gate (global_energy_monitor is a raw_only root, datacore/signal_ladder.json). GEM publishes this release under CC BY 4.0, freely resellable with attribution.", preview: "/api/data/coal-mine-features" },
      { path: "/api/v1/data/iron-ore-mines", params: "-", desc: "Global Energy Monitor Global Iron Ore Mines Tracker: 949 iron ore mines worldwide, each carrying a lowercase lifecycle operating-status bucket (operating/proposed/mothballed/retired/shelved/cancelled/unknown), stated production (2022-2024, thousand tonnes/year), design capacity, and reserve/resource tonnage, owner, parent, and country/region. RAW catalogued reference data — no forecast, valuation, or trading claim; not wired into any ladder gate (global_energy_monitor is a raw_only root, datacore/signal_ladder.json). GEM publishes this release under CC BY 4.0, freely resellable with attribution.", preview: "/api/data/iron-ore-mines" },
      { path: "/api/v1/data/chemicals", params: "-", desc: "Global Energy Monitor Global Chemicals Inventory: 868 chemical plants worldwide, each carrying catalogued primary/secondary products and a primary feedstock family bucket (coal/natural_gas/petroleum/ngl/low_carbon/other, derived by presence-priority over GEM's free-text semicolon-separated Feedstock column, never inferring a feedstock the row doesn't state), owner, and country/region. RAW catalogued reference data — no output, valuation, or trading claim; not wired into any ladder gate (global_energy_monitor is a raw_only root, datacore/signal_ladder.json). GEM publishes this release under CC BY 4.0, freely resellable with attribution.", preview: "/api/data/chemicals" },
      { path: "/api/v1/data/iron-steel-plants", params: "-", desc: "Global Energy Monitor Global Iron and Steel Tracker: 1,293 iron and steel plants worldwide, each carrying a classified primary production-technology bucket (bf_bof/dri/eaf/if/other, derived by presence-priority over GEM's free-text semicolon-separated Main production equipment column, never inferring a technology the row doesn't state), product category, workforce size, lifecycle dates, owner, parent, and country/region. Each plant's `units` array carries its individual furnaces (joined by plant id from GEM's companion steel-unit-level release, 1,210 of 1,293 plants / 3,554 units total): furnace type (eaf/bof/induction/open_hearth), an 8-value catalogued lifecycle status (operating/operating pre-retirement/announced/construction/mothballed/mothballed pre-retirement/retired/cancelled), current capacity (ttpa), dates, and manufacturer. RAW catalogued reference data — no forecast, valuation, or trading claim; not wired into any ladder gate (global_energy_monitor is a raw_only root, datacore/signal_ladder.json). GEM publishes this release under CC BY 4.0, freely resellable with attribution.", preview: "/api/data/iron-steel-plants" },
      { path: "/api/v1/data/lng-shipyards", params: "-", desc: "Global Energy Monitor Global LNG Carrier Tracker, AGGREGATED BY SHIPBUILDING YARD (32 yards, 1,125 located carriers) — each row is where GEM's tracked LNG carriers were physically BUILT, not a vessel position (the release's only per-carrier coordinate is the build yard's location; live-verified this thread: 1,125 located carriers map to exactly 32 distinct yard coordinates, one shipbuilder per coordinate). Carries carrier counts by lifecycle status (active/on_order/proposed/other) and summed nameplate capacity (cbm) per yard. RAW catalogued reference data — no forecast, valuation, or trading claim; not wired into any ladder gate (global_energy_monitor is a raw_only root, datacore/signal_ladder.json). GEM publishes this release under CC BY 4.0, freely resellable with attribution.", preview: "/api/data/lng-shipyards" },
      { path: "/api/v1/data/steel-raw-materials", params: "-", desc: "Global Energy Monitor Production-Consumption of Met Coal & Iron Ore by Steel Industry: national met-coal/iron-ore mining and pig-iron/DRI production-consumption balance, one row per country. A country-level ACCOUNTING STATISTIC, not a forecast, valuation, or trading signal — not wired into any ladder gate (global_energy_monitor is a raw_only root, datacore/signal_ladder.json). GENUINELY DIFFERENT SHAPE from the rest of the GEM family: no per-row coordinates, so this endpoint also returns a country-choropleth GeoJSON (joined by name onto the vendored Natural Earth 1:110m admin0 boundaries) alongside the flat balance rows; countries with a polygon but no GEM record render as 'no data', never a false zero. GEM publishes this release under CC BY 4.0, freely resellable with attribution.", preview: "/api/data/steel-raw-materials" },
      { path: "/api/v1/data/jodi-oil-stocks", params: "-", desc: "JODI World Primary database TOTCRUDE closing-stock levels: latest reported closing crude-oil stock level (thousand barrels) per reporting area, with the prior period and its delta, sorted by level descending. Each row carries its OWN reporting period — per-area staleness is never smoothed over, some areas stopped reporting TOTCRUDE years before the archive's overall latest period. GATE 1 (DATA) PASSED 2026-08-06 (reconciles against EIA within 1.2%, scripts/jodi_eia_reconcile.py). GATE 2 (SIGNAL) KILLED 2026-08-06 — a pre-registered non-OECD stock-build composite found no significant BNO/USO forward-return signal in any of 4 pre-registered comparisons. RAW self-reported levels only, no predictive claim. JODI data are free with acknowledgment, freely resellable with attribution.", preview: "/api/data/jodi-oil-stocks" },
      { path: "/api/v1/data/un-comtrade", params: "-", desc: "UN Comtrade USA bilateral goods-trade archive: latest reported period per partner (China/Mexico/Canada/Japan/Germany/South Korea) — imports CIF, exports FOB, computed trade balance, and the prior-period import delta, sorted by import value descending. GATE 1 (DATA) PASSED 2026-09-07 (every partner's CIF import value reconciles against FRED's independent Census-Bureau customs-basis import series within a stable, narrow CIF/customs offset band — means 1.01-1.06, stdev<=0.0097, n=21 months each). GATE 2 (SIGNAL) not attempted — this root was flagged too lagged for direct alpha, structural-thesis input only (research/data_census.md). RAW self-reported trade levels only, no predictive claim. UN Comtrade's own terms are free with citation but do not permit bulk redistribution of the raw database — conditional resell, see license_marks.", preview: "/api/data/un-comtrade" },
      { path: "/api/v1/data/flight-restrictions-history", params: "?days<=31 (default 7)", desc: "Record of US temporary flight restrictions: every notice that appeared on or left the FAA's public list (tfr.faa.gov), from this server's own reads of that list every 30 minutes, recording since 2026-11-22. The FAA's list shows only what is listed now and keeps no history; this is the history. Each event carries the two reads the change fell between (`prev_read`, `seen`), the notice number, the FAA's own type/facility/state/description, and the period the notice itself published; `days` says for each UTC day whether it was recorded at all. Thirty-minute resolution; US only; a changed restriction is a new notice number (one 'left' and one 'listed', not linked); outlines and notice text are not in this answer. At most 31 days and 500 events a call (`events_cut` counts older ones left out). RAW record, no predictive claim: nothing has been tested on it (NOT gate-2 tested), NOT a trading signal. Not for flight planning or any operational use. The list is public-domain US government work; the record is our own compilation, freely resellable.", preview: "/api/data/swim/notam/tfrs/history" },
      { path: "/api/v1/signals", params: "-", desc: "Signals PRODUCT catalog: every root datacore/signal_ladder.json records as having passed ladder gate 2 (SIGNAL — statistical discrimination on out-of-sample data, no trading involved), one row each with the product name, what it measures, the EXACT channel gate 2 validated (never wider than the ladder note), a live headline with its own generated_at and state (live / warming_up / unavailable), cadence, the row's own license posture, and the keyed v1 endpoint that serves that signal's full board; plus `in_validation` (gate2_pending roots — in validation, NOT products), `unwired` (validated roots with no product surface — must be empty; signalProducts.test.ts pins it against the real ladder) and the five gate definitions. Same payload as the public preview /api/data/signal-products, under the keyed envelope. NOT tradeable: every row is gate 2, not gate 3 (a backtested entry/exit rule) — `tradeable: false` on each; the bot trades none of it. Composition only — no new computation, no new poller: each headline is that signal endpoint's own number (the GNSS poller's 10-min cache reads warming_up on a fresh deploy until its first 21-day archive scan completes; the wiki board computes per request). Catalog-level mark = the strictest posture among the rows (share-alike today); each row's `license` is authoritative for that row.", preview: "/api/data/signal-products" },
      { path: "/api/v1/meta", params: "-", desc: "This document.", preview: "/api/v1/meta" },
    ],
    coming_gated: [
      "tank-fill readings (Sentinel-2 — ladder gate 2 not yet passed; experimental readings stay internal)",
    ],
    status_codes: STATUS_CODES,
    notes: API_NOTES,
    agent_tools: "/api/v1/agent-tools",
    openapi_spec: "/api/v1/openapi.json",
    limits: TIER_LIMITS,
    license_marks: LICENSE_MARKS,
    disclaimer: "Data as-is; not for safety-of-life use; attribution and share-alike marks travel with each response.",
  };
}

/** Agent tool spec — the LIVE API rendered as function-calling tool
 *  definitions so a developer can hand VolTradeAI's verified physical-world
 *  data straight to an AI agent (Anthropic tool use, OpenAI functions, or an
 *  MCP server). Derived from the SAME live endpoint set as apiMeta(), so
 *  gated signals can never leak in; each tool names the license_marks key(s)
 *  of what it returns, so provenance and freshness travel into the agent's
 *  context, not just the raw number. Public — it is documentation, not data;
 *  the calls themselves still require an x-api-key. This is the "ground-truth
 *  layer for AI agents" surface: an agent grounded here answers from observed,
 *  archived measurement instead of model-generated plausibility. */
export function agentToolSpec(baseUrl = "https://voltradeai.com") {
  const tools = [
    {
      name: "voltrade_get_track",
      description: "Recent position track for one aircraft, vessel, or train from VolTradeAI's own continuously-recorded archive. Returns observed, timestamped positions — ground truth, not a prediction.",
      input_schema: {
        type: "object",
        properties: {
          kind: { type: "string", enum: ["aircraft", "vessels", "trains"], description: "Asset class." },
          id: { type: "string", description: "icao24 (aircraft, 6 hex characters), MMSI (vessel, 9 digits), or train id." },
          hours: { type: "integer", minimum: 1, maximum: 48, default: 24, description: "Lookback window in hours (max 48). Positions are read from midnight UTC of the day before, so the answer's `window` can be shorter." },
        },
        required: ["kind", "id"],
      },
      endpoint: "GET /api/v1/tracks/{kind}/{id}?hours={hours}",
      returns_provenance: ["tracks/aircraft", "tracks/vessels", "tracks/trains"],
    },
    {
      name: "voltrade_port_dwell_stats",
      description: "Per-port dwell statistics over 9 imagery-verified port geofences: completed calls, ships in-port now, median dwell, and 3x-median anomaly flags. RAW overlay — descriptive, not a trading signal.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/portdwell",
      returns_provenance: ["stats/portdwell"],
    },
    {
      name: "voltrade_shadow_fleet_stats",
      description: "Dark-ship RAW statistics: AIS gap events, identity candidates, and STS-zone loitering counts, with honest coverage caveats. RAW overlay — not a signal.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/shadow",
      returns_provenance: ["stats/shadow"],
    },
    {
      name: "voltrade_archive_stats",
      description: "Archive growth metadata: streams recorded, sample counts, and days of history — how much verified physical-economy data the platform holds.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/archive",
      returns_provenance: ["stats/archive"],
    },
    {
      name: "voltrade_replay_window",
      description: "Replay window manifest for one time window and one map view: for each requested layer (aircraft, vessels, trains, fires, alerts, gauges, gnss = GPS integrity cells counted from the aircraft archive, tfr = our record of the FAA flight restriction list, grid = EIA-930 demand per balancing authority, chokepoints = our strait gate-line crossings record), the existing read that serves it (a URL already set to the window and view; an {at} in it is the playhead as an ISO time), the time range VolTradeAI's own archive actually holds inside the window, and its gaps, each 'missing' (nothing recorded) or 'expired' (older than the layer's replay retention), plus how many hours or days sit on the server and how many only in cold storage. Built from archive file listings and the offload ledger, never by reading a file: a held hour means the archive has a file for that hour somewhere in the world, not that anything passed through the view. A layer whose archive cannot be listed says coverage 'unknown'. Metadata about the archive, not the positions themselves; RAW, no predictive claim.",
      input_schema: {
        type: "object",
        properties: {
          layers: { type: "string", description: "Comma list of aircraft, vessels, trains, fires, alerts, gauges, gnss, tfr, grid, chokepoints." },
          bbox: { type: "string", description: "Map view as w,s,e,n in degrees (lon -180..180, lat -90..90)." },
          from: { type: "integer", description: "Window start, unix seconds. Give with `to`, or omit both for the last 24 hours." },
          to: { type: "integer", description: "Window end, unix seconds; at most 30 days after `from`." },
          zoom: { type: "number", minimum: 0, maximum: 22, default: 5, description: "Map zoom, passed through to the window read's level of detail." },
          step: { type: "integer", enum: [60, 300, 900, 3600], description: "Optional replay step in seconds, passed through to the window read." },
        },
        required: ["layers", "bbox"],
      },
      endpoint: "GET /api/v1/replay/window?layers={layers}&bbox={bbox}&from={from}&to={to}&zoom={zoom}&step={step}",
      returns_provenance: ["replay/window"],
    },
    {
      name: "voltrade_disruptions",
      description: "RAW disruption detections over VolTradeAI's own archives for a time range (at most 31 days; default the last 7). Three rules: gnss_onset (a 2-degree cell where >= 10 aircraft broadcast a GPS integrity reading, >= 3 at NIC 0 and >= 10% of them, while the same UTC hour's median share over the prior 7 days was < 2%; hours when the global feed was outside 0.5-2x its usual volume are not evaluated), strait_drop (a UTC day at an IHO S-23 strait gate with <= 50% of the median crossings of its prior 28 complete days, the gate covered by our receivers and the vessels seen near it holding >= 80% of their median; it cannot fire until 28 complete days exist, and the answer says how many are recorded), faa_program (a ground stop or ground delay program as the FAA declared it; start is our first capture, a lower bound; end only as published). Each event carries the observed values, the baseline, the exclusions it passed and its source; per-rule status says how many hours or days were evaluated or excluded. RAW detections, not a signal and not a verdict on cause.",
      input_schema: {
        type: "object",
        properties: {
          from: { type: "integer", description: "Range start, unix seconds. Give with `to`, or omit both for the last 7 days." },
          to: { type: "integer", description: "Range end, unix seconds; at most 31 days after `from`." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/disruptions?from={from}&to={to}",
      returns_provenance: ["disruptions"],
    },
    {
      name: "voltrade_get_graph",
      description: "Everything Graph v1 — Form 4 insider filings, entity_map operator->ticker joins, and AIS port-call edges, joined into one node/edge graph. Omit entity for counts-only; pass an entity to get its neighborhood. RAW overlay — asserts filed relationships with provenance, no predictive claim.",
      input_schema: {
        type: "object",
        properties: {
          entity: { type: "string", description: "Optional: ticker, MMSI, CIK, or facility id. Omit for graph-wide counts only." },
          hops: { type: "integer", minimum: 0, maximum: 3, default: 1, description: "Neighborhood radius when entity is given." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/graph?entity={entity}&hops={hops}",
      returns_provenance: ["graph"],
    },
    {
      name: "voltrade_plant_operations_stats",
      description: "Per-facility power-plant utilization ground truth (summed gross load MWh, summed operating hours) from the U.S. EPA's own unit-level Continuous Emissions Monitoring (CEMS) reporting, TX pilot scope, quarterly cadence. Public-domain US federal data, freely resellable. RAW overlay — direct plant-utilization ground truth, not a trading signal.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/plant-operations",
      returns_provenance: ["stats/plant-operations"],
    },
    {
      name: "voltrade_secftd_stats",
      description: "SEC CNS fails-to-deliver leaderboard for the newest published settlement date: top fail balances by share quantity (>=100k share floor, stated), from the SEC's own half-month CNS files. A fail BALANCE (level), not a daily flow, published on a 2.5-4.5 week SEC lag. Public-domain US federal data, freely resellable. RAW overlay — a crowded/settlement-stress indicator, not a standalone trading signal.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/secftd",
      returns_provenance: ["stats/secftd"],
    },
    {
      name: "voltrade_midas_stats",
      description: "SEC MIDAS individual-security market-structure metrics: cross-sectional lit/hidden/odd-lot/cancel-to-trade data per (date, ticker) from the SEC's own quarterly files (multi-quarter publish lag). Rank scale differs by kind (Stock deciles 1-10, ETF quartiles 1-4, never comparable). Public-domain US federal data, freely resellable. RAW overlay — a candidate HFT-colonization filter, not a validated trading signal (gate-2 unattempted).",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/midas",
      returns_provenance: ["stats/midas"],
    },
    {
      name: "voltrade_occ_volume_stats",
      description: "OCC daily cleared options volume: top underlyings by customer/market-maker put-call split (quantity counts each clearing side, from the Options Clearing Corporation's own daily volume report). Public-domain-adjacent but OCC-permission-conditional resell — not U.S. government work product like the SEC MIDAS/FTD tools above. GATE 1 (DATA) PASSED — verified 0 difference against OCC's own published monthly total. GATE 2 (SIGNAL): the customer call/put-skew hypothesis was KILLED (pre-registered direction reversed, and the reversed direction also failed independent out-of-sample replication) — RAW overlay only, not a validated trading signal.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/occ-volume",
      returns_provenance: ["stats/occ-volume"],
    },
    {
      name: "voltrade_earnings_language",
      description: "Most-recent SEC 8-K Item 2.02 filings: as-filed Exhibit 99 earnings press-release text per company, with resolved ticker and exact filing/acceptance timestamps (lookahead-free). RAW as-filed display — gate-2 signal testing (does guidance-language tone predict forward returns) has only a preliminary, INCOMPLETE pilot result, not a validated trading signal. Exhibit text is issuer-authored, not government work product like the SEC MIDAS/FTD tools above — conditional resell.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/earnings-language",
      returns_provenance: ["data/earnings-language"],
    },
    {
      name: "voltrade_earnings_language_history",
      description: "Accumulated SEC 8-K Item 2.02 earnings-language filing archive (recording since 2026-07-04; `days` reaches back 90, from/to reaches any window back to the start), merged with the latest poll so the newest filing shows even before its day file is re-read. Paged by whole archive days: `covered` names the days actually read, `truncated` says whether older days in the window were left out, `next` continues the walk. The multi-day companion to voltrade_earnings_language above, which returns only the newest poll cache — same as-filed Exhibit 99 shape and the same conditional-resell posture, not a separate root or a separate license. GATE 1 (DATA) PASSED for extraction. NOT a trading signal — gate-2 (does guidance-language tone predict forward returns) has only an encouraging but INCOMPLETE preliminary pilot.",
      input_schema: {
        type: "object",
        properties: {
          days: { type: "integer", minimum: 1, maximum: 90, default: 30, description: "Legacy lookback window in days ending today (max 90). Ignored when from/to is given." },
          from: { type: "string", description: "Oldest UTC archive day to read, YYYY-MM-DD (clamped to the archive start, 2026-07-04)." },
          to: { type: "string", description: "Newest UTC archive day to read, YYYY-MM-DD (clamped to today). Continue a truncated page by sending the response's `next` query, which sets this to its `next_to`." },
          limit: { type: "integer", minimum: 1, maximum: 500, default: 500, description: "Page cap in filings. Whole archive days are atomic, so a page stops BEFORE the day that would exceed it (the newest day is always included whole)." },
          text: { type: "string", enum: ["0", "1"], default: "1", description: "`0` omits the ~23 KB exhibit text from every filing (textLength/exhibitUrl stay) so a season of metadata fits one page." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/earnings-language-history?days={days}&from={from}&to={to}&limit={limit}&text={text}",
      returns_provenance: ["data/earnings-language"],
    },
    {
      name: "voltrade_appstore_rankings",
      description: "Daily App Store chart rank + rating counts for a 16-app hand-verified consumer watchlist (DUOL/BMBL/MTCH/HOOD/COIN/RBLX-class, US/GB/CA storefronts). RAW display — GATE 2 (rank/rating trends vs company-reported metrics) needs ~90 days of history and has NOT been attempted yet. Android is dark (Google Play ToS-blocked, stated honestly, never backfilled). Public Apple feeds, conditional resell.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/appstore-rankings",
      returns_provenance: ["data/appstore-rankings"],
    },
    {
      name: "voltrade_appstore_rankings_history",
      description: "Accumulated App Store rank/rating archive — the multi-day companion to voltrade_appstore_rankings above, which returns only the latest poll cache. Same watchlist and RAW shape, same GATE 1 (DATA) PASSED / GATE 2 NOT-ATTEMPTED status, and the same conditional-resell posture as voltrade_appstore_rankings — not a separate root or a separate license. No ticker param: the watchlist-wide daily trend (ranked_slots/total_slots is the day's own fetched-row ratio). ticker param: that app's own rank+rating series read directly from the day-archive.",
      input_schema: {
        type: "object",
        properties: {
          days: { type: "integer", minimum: 1, maximum: 90, default: 30, description: "Lookback window in days (max 90)." },
          ticker: { type: "string", description: "Optional ticker from the 16-app watchlist — returns that app's own rank+rating series instead of the watchlist-wide trend." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/appstore-rankings-history?days={days}&ticker={ticker}",
      returns_provenance: ["data/appstore-rankings"],
    },
    {
      name: "voltrade_github_activity",
      description: "Weekly merged-PR + commit + unique-actor counts for a 15-org hand-verified develop-in-public engineering watchlist (MDB/NET/DDOG/PLTR-class). RAW display — GATE 2 (does commit/PR velocity lead or confirm market-priced trends) has NOT been attempted, and the module's own sober prior expects real structure for at most a third of the panel, not the whole watchlist.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/github-activity",
      returns_provenance: ["data/github-activity"],
    },
    {
      name: "voltrade_github_activity_history",
      description: "Accumulated GitHub org activity archive — the multi-week companion to voltrade_github_activity above, which returns only the latest poll cache. Same watchlist and RAW shape, same GATE 1 (DATA) PASSED / GATE 2 NOT-ATTEMPTED status, and the same conditional-resell posture as voltrade_github_activity — not a separate root or a separate license. No ticker param: the watchlist-wide per-week trend (orgs_reporting + summed merged-PR/commit totals, a total is null when an org has no figure for that week). ticker param: that org's own weekly series, read from a full archive scan (a given week's record can land in any day's file under this root's poll design).",
      input_schema: {
        type: "object",
        properties: {
          weeks: { type: "integer", minimum: 1, maximum: 90, default: 26, description: "Lookback window in weeks (max 90)." },
          ticker: { type: "string", description: "Optional ticker from the 15-org watchlist — returns that org's own weekly series instead of the watchlist-wide trend." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/github-activity-history?weeks={weeks}&ticker={ticker}",
      returns_provenance: ["data/github-activity"],
    },
    {
      name: "voltrade_crop_conditions",
      description: "Most-recent week's USDA NASS national weekly crop condition ratings (5 classes) for corn + soybeans, Monday releases in season. GATE 1 (DATA) PASSED — verified 0pp difference against USDA's own published Crop Progress bulletin. RAW display — condition-DELTA signal testing (GATE 2, vs forward grain futures returns) has NOT been attempted. Public-domain US federal data, freely resellable.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/crop-conditions",
      returns_provenance: ["data/crop-conditions"],
    },
    {
      name: "voltrade_crop_conditions_history",
      description: "Accumulated USDA NASS crop-condition archive — the multi-week companion to voltrade_crop_conditions above, which returns only the latest poll cache. Same GATE 1 (DATA) PASSED / GATE 2 NOT-ATTEMPTED status, and the same public-domain resell posture as voltrade_crop_conditions — not a separate root or a separate license. No commodity param: both CORN and SOYBEANS pivoted to {class: pct} per week, ascending — the shape a condition-DELTA gate-2 test needs directly. commodity param: that commodity's own raw weekly rows (all 5 classes), read from a full archive scan (a given week's row can land in any day's file, since the underlying QuickStats call requests the whole season on every poll).",
      input_schema: {
        type: "object",
        properties: {
          weeks: { type: "integer", minimum: 1, maximum: 104, default: 52, description: "Lookback window in weeks (max 104)." },
          commodity: { type: "string", enum: ["CORN", "SOYBEANS"], description: "Optional — returns that commodity's own raw weekly rows instead of the pivoted both-commodity trend." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/crop-conditions-history?weeks={weeks}&commodity={commodity}",
      returns_provenance: ["data/crop-conditions"],
    },
    {
      name: "voltrade_vix_term_structure",
      description: "Cboe VIX1D/VIX9D/VIX/VIX3M/VIX6M/VVIX daily close term structure plus two derived ratios (vix/vix3m contango-vs-backwardation, vix9d/vix front-end stress), from Cboe's own daily index price feed. GATE 1 (DATA) PASSED — Cboe's own VIX close matched FRED's independently-published VIXCLS series exactly on every date spot-checked. RAW / regime-feature display — GATE 2 (does the term-structure shape predict forward returns) has NOT been attempted; not wired into any trading decision today. Cboe informational-use terms, not government work product like the SEC/EPA/USDA tools above — conditional resell.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/vix-term-structure",
      returns_provenance: ["stats/vix-term-structure"],
    },
    {
      name: "voltrade_nrc_reactor_status",
      description: "Daily percent-of-rated-thermal-power for every operating U.S. NRC-licensed reactor unit, from the NRC's own Power Reactor Status Reports, plus a per-plant join (units grouped onto the registry's plant lat/lon, mean reported power bucketed into full/reduced/outage/unknown — a single-unit outage at an otherwise-full multi-unit plant reads as 'reduced,' with the unit-level detail preserved, never collapsed away). GATE 1 (DATA) PASSED — units matched against the WRI/HIFLD plant registry. RAW display — the outage-adjacent SIGNAL hypothesis (research/open_questions.md POWER-PLANT SIGNAL HYPOTHESES) has NOT been gate-2 tested. Public-domain US federal data, freely resellable.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/nrc-reactor-status",
      returns_provenance: ["stats/nrc-reactor-status"],
    },
    {
      name: "voltrade_thirteenf_holdings",
      description: "Most-recent SEC EDGAR 13F-HR institutional holdings filings: manager identity, filing period, and the full as-filed holdings table (issuer, CUSIP, shares, value, investment discretion) for focused managers holding <=250 positions — mega-managers over that cap return a summary-only record (holdingsOmitted=true) rather than an index-hugging wall of rows, the same hypothesis-driven cap the archive itself applies (EDGE DOCTRINE: fish where whales can't). Unlike the /data map's top-25-by-value display trim, this tool returns every stored position for a focused filing. RAW as-filed display, no predictive claim — GATE 2 (does new small-cap position clustering by capacity-constrained managers precede 60-90 day outperformance; the 45-day filing lag is modeled honestly, holdings are stale when public) has NOT been attempted. Filings are submitted by the reporting manager, not government-authored like the SEC MIDAS/FTD tools above — conditional resell.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/13f-holdings",
      returns_provenance: ["data/13f-holdings"],
    },
    {
      name: "voltrade_thirteenf_holdings_history",
      description: "Accumulated SEC EDGAR 13F-HR filing archive (recording since 2026-07-05; `days` reaches back 120, from/to reaches any window back to the start) merged with the latest poll — the multi-day companion to voltrade_thirteenf_holdings above, which returns only the newest poll cache. Paged by whole archive days: `covered` names the days actually read, `truncated` says whether older days in the window were left out, `next` continues the walk — in the quarterly filing season (the 45-day deadline) a 500-filing page spans a day or two, and the page says so. To ask what was FILED in a range of days, send filed_from/filed_to: on a deadline day the 15-minute poll archives a fraction of the filings (27% of 2026-11-16, measured) and the rest are recovered on later nights and stored under the night they were recovered, so an archive-day window does not hold them under their own day; a filed-day page lists each filed day with EDGAR's own index count (`edgar_index`) and whether the archive holds every one (`complete`; null means the day has not been checked and is the poll's sample). A filed day is returned whole, so a deadline day (1,712 filings on 2026-11-16) exceeds `limit` when it is the first day in a page. Same as-filed shape and the same conditional-resell posture, not a separate root or a separate license. Holdings tables stay at their FULL as-filed size (up to FOCUSED_MAX_HOLDINGS=250 per filing) rather than the RAW route's 25-row UI display trim, so this tool and voltrade_thirteenf_holdings never disagree on a filing's holdings count. GATE 1 (DATA) PASSED for extraction. NOT a trading signal — GATE 2 (new small-cap position clustering vs 60-90d forward returns) has NOT been attempted.",
      input_schema: {
        type: "object",
        properties: {
          days: { type: "integer", minimum: 1, maximum: 120, default: 30, description: "Legacy lookback window in days ending today (max 120 — wider than most /history tools, matching 13F's quarterly filing cadence). Ignored when from/to is given." },
          from: { type: "string", description: "Oldest UTC archive day to read, YYYY-MM-DD (clamped to the archive start, 2026-07-05)." },
          to: { type: "string", description: "Newest UTC archive day to read, YYYY-MM-DD (clamped to today). Continue a truncated page by sending the response's `next` query, which sets this to its `next_to`." },
          filed_from: { type: "string", description: "Oldest FILED day to read, YYYY-MM-DD. Sending filed_from or filed_to switches the page to the filed-day window and days/from/to are ignored. Alone, it runs to today." },
          filed_to: { type: "string", description: "Newest FILED day to read, YYYY-MM-DD (clamped to today). Alone, it reads the 30 days ending there. Continue a truncated filed-day page by sending the response's `next` query." },
          limit: { type: "integer", minimum: 1, maximum: 500, default: 500, description: "Page cap in filings. Whole days are atomic (archive days, or filed days on a filed-day page), so a page stops BEFORE the day that would exceed it (the newest day is always included whole)." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/13f-holdings-history?days={days}&from={from}&to={to}&filed_from={filed_from}&filed_to={filed_to}&limit={limit}",
      returns_provenance: ["data/13f-holdings"],
    },
    {
      name: "voltrade_fred_macro",
      description: "FRED (Federal Reserve Bank of St. Louis) macro regime cluster: 28 Fed/US-government-produced series spanning rates & curve (3-month through 30-year Treasury yields, 10Y-2Y and 10Y-3M spreads, Fed Funds, SOFR, breakeven inflation), financial stress (St. Louis Fed / Chicago Fed indexes), labor (jobless claims, unemployment, payrolls), inflation (CPI, core CPI, core PCE), activity (industrial production, housing starts/permits, retail sales), money & liquidity (M2, Fed balance sheet, reverse repo), and commodities/dollar (WTI, trade-weighted dollar) — each with its latest value, prior value, and a recent history window. REGIME INPUT feed, NOT a direct trading signal on its own, and gate-2 signal testing has NOT been attempted. 3 third-party-copyrighted series in the same underlying module (CBOE VIX, ICE BofA HY OAS, UMich Consumer Sentiment) are archived for internal regime use only and are EXCLUDED from this tool's response. Public-domain US federal/Fed data, freely resellable.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/fred-macro",
      returns_provenance: ["stats/fred-macro"],
    },
    {
      name: "voltrade_eu_macro",
      description: "European macro regime cluster: ECB EUR/USD reference rate, €STR (euro short-term rate), weekly Eurosystem balance-sheet total, Eurostat EA20 industrial production, and the 10Y Bund yield (Deutsche Bundesbank) — 5 curated series, each with its latest value, prior value, and a recent history window. REGIME INPUT feed, the same framing as the FRED macro cluster (voltrade tools above) — NOT a direct trading signal on its own, and gate-2 signal testing has NOT been attempted. All three sources are keyless and free; commercial reuse is permitted with attribution, verified verbatim from each source's own reuse-policy document at build time.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/stats/eu-macro",
      returns_provenance: ["stats/eu-macro"],
    },
    {
      name: "voltrade_bank_failures",
      description: "Most-recent US bank failures/assistance events from the FDIC's own failures endpoint: institution name, FDIC cert, fail date, city/state, charter class, assets/deposits at failure ($ thousands), and estimated DIF loss (null until the FDIC estimates it). GATE 1 (DATA) PASSED — 3 of 4 sampled failures exact-matched an independent FDIC Call Report and the FDIC's own press-release figures; the one discrepancy was traced to the FDIC's financials index lagging its own failures record for the most recent event, not a parsing defect. RAW display — the deposit-flight-leads-KRE SIGNAL hypothesis has NOT been gate-2 tested. Public-domain US federal data, freely resellable.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/bank-failures",
      returns_provenance: ["data/bank-failures"],
    },
    {
      name: "voltrade_clinical_trials",
      description: "ClinicalTrials.gov industry-sponsored Phase 2/3 change events from the last 14 days, recorded by diffing our own daily registry snapshots: primary-completion-date shifts (shiftDays, positive = delayed), status changes, new registrations, window entries/exits. Each event carries NCT id, sponsor, phase, conditions, enrollment, a coarse flag for month-only dates, and ticker/cik where the sponsor's exact normalized name matches an SEC pharma/biotech filer (identity-only current-day snapshot join, null for most events). Dates are sponsor self-reported. RAW display — the delay-predicts-underperformance SIGNAL has NOT been gate-2 tested (archive began 2026-10-19; gate 2 needs >= 52 weeks). Public-domain US federal data, freely resellable with attribution.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/clinical-trials",
      returns_provenance: ["data/clinical-trials"],
    },
    {
      name: "voltrade_fda_events",
      description: "FDA binary-event calendar: openFDA drugsfda approvals as published (t=approval; backward-looking) plus Federal Register FDA advisory-committee meeting notices (t=adcom; forward-looking, with a parse-confidence flag on the meeting date — unparsed means the date could not be extracted, not that none exists). Each event carries sponsor, brand/committee, title, date, publication date and an evidence url where applicable. NO PDUFA target dates exist in this feed (21 CFR 314.430 — FDA cannot confirm pending applications); absence of an event is not absence of a catalyst. No ticker join: sponsor names are as filed. RAW display — the IV-ramps-into-catalysts SIGNAL has NOT been gate-2 tested. Public-domain US federal data, freely resellable with attribution.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/fda-events",
      returns_provenance: ["data/fda-events"],
    },
    {
      name: "voltrade_border_waits",
      description: "CBP land-border wait times, latest hourly snapshot: per crossing and lane class (commercial standard, commercial FAST, passenger standard) the delay in minutes, lanes open, and the status string as published (localized by CBP's serving region). A null delay means not published, never zero. Join on port_number. RAW reference data, NOT a trading signal: the freight-delay hypothesis has NOT been gate-2 tested.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/border-waits",
      returns_provenance: ["data/border-waits"],
    },
    {
      name: "voltrade_fmcsa_oos",
      description: "FMCSA motor-carrier out-of-service orders over a trailing 45-day window (polled every 6h): per order the status (ACTIVE/INACTIVE/PENDING) and rescind_date as published. An order rescinded after it ages out of the window is not re-observed. RAW enforcement log, NOT a trading signal: the aggregate-volume vs trucking-returns hypothesis has NOT been gate-2 tested.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/fmcsa-oos",
      returns_provenance: ["data/fmcsa-oos"],
    },
    {
      name: "voltrade_rail_traffic",
      description: "Class I railroad weekly carloads (STB EP 724; BNSF/CN/CPKC/CSX/KCS/NS/UP), newest archived week summed system-wide: per commodity category the latest week, prior week and week-over-week delta (intermodal flagged), plus per-railroad latest-week totals. GATE 1 (DATA) PASSED against FRED/BTS-AAR national series. NOT a trading signal: GATE 2 was REJECTED 2026-09-28 (intermodal-growth extremes vs IYT, p=0.43, wrong sign); RAW display, no predictive claim. Sums across railroads double-count interchanged cars, so this is an activity measure, not a national total. Public-domain US government data, freely resellable with attribution.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/rail-traffic",
      returns_provenance: ["data/rail-traffic"],
    },
    {
      name: "voltrade_dts",
      description: "US Treasury Daily Statement, Table II, newest business day: deposits and withdrawals of operating cash by transaction category (withheld income/employment taxes, corporate taxes, FUTA, etc.) as today / month-to-date / fiscal-year-to-date amounts in $ millions as published, ~1-2 business-day lag. RAW display — the withheld-tax payroll-nowcast SIGNAL has NOT been gate-2 tested; this is NOT a trading signal and carries no predictive claim. Public-domain US federal data, freely resellable with attribution.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/dts",
      returns_provenance: ["data/dts"],
    },
    {
      name: "voltrade_tff",
      description: "CFTC Traders in Financial Futures, futures-only, newest weekly report: per financial-futures market (equity index, rates, FX class) the open interest and long/short/spread positions of dealer/intermediary, asset manager, leveraged money and other-reportable traders, plus non-reportable longs/shorts (Tuesday as-of, Friday publish). GATE 1 (DATA) PASSED: rows reconcile to CFTC's own accounting identities. GATE 2 KILLED 2026-08-03: the leveraged-money-extremes-mean-revert hypothesis was REJECTED across 7 ETF/futures pairs; this is raw positioning, NOT a trading signal, and carries no predictive claim. Futures-only (excludes options). Public-domain US federal data, freely resellable with attribution.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/tff",
      returns_provenance: ["data/tff"],
    },
    {
      name: "voltrade_treasury_auctions",
      description: "US Treasury auction results from the last 30 days from TreasuryDirect: per auction the CUSIP, type (Bill/Note/Bond/TIPS/FRN/CMB), term, auction/issue/maturity dates, reopening flag, bid-to-cover, high yield or discount rate, average/median rate, accepted amounts, and the primary-dealer/direct/indirect split. dealer_take is DERIVED (primary-dealer accepted / competitive accepted) from the published columns. Results only: no tail metric (when-issued quotes are paid data) and no forward calendar. RAW display — the dealer-take / bid-to-cover SIGNAL has NOT been gate-2 tested. Public-domain US federal data, freely resellable with attribution.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/treasury-auctions",
      returns_provenance: ["data/treasury-auctions"],
    },
    {
      name: "voltrade_gnss_integrity_signal",
      description: "Per-altitude-band GNSS position-integrity degradation over the Baltic corridor (Gdańsk to Gotland), from our own broadcast-origin ADS-B archive: a one-tailed exact binomial test per altitude band, testing whether the candidate region's nic==0 (zero position-integrity containment) rate is elevated beyond chance versus a control region's own observed rate as the null, at p<0.01. THE FIRST GATE 2 (SIGNAL)-PASSED root on this API — found in two runs in August 2026 (datacore/signal_ladder.json, gnss_integrity_adsb, gate2_pass). GATE 1 is PARTIAL, not full: DTU Space's Bornholm RF station independently corroborates the phenomenon and region, not this exact sample's specific dates. NOT tradeable — this is gate 2 (statistical discrimination), not gate 3 (backtested entry/exit); no position sizing or trading decision is made from it. Aircraft-archive-derived, ODbL 1.0 share-alike (adsb.lol) lineage, same as the tracks/aircraft tool above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/gnss-integrity-signal",
      returns_provenance: ["data/gnss-integrity-signal"],
    },
    {
      name: "voltrade_wiki_attention_signal",
      description: "Live per-ticker Wikimedia pageview z-score board (23-ticker seed) plus the frozen result table of the validated study behind it: a pageview attention spike (z>=2.0 vs a trailing up-to-90-day baseline, at least 20 days of baseline) on a small/mid-cap ticker's article is followed by elevated forward trading volume, net of a same-day-or-prior-day SEC 8-K (small/mid-cap and mega-cap effect tables, Bonferroni-corrected across a 10-cell family at alpha=0.005). THE SECOND GATE 2 (SIGNAL)-PASSED root on this API after voltrade_gnss_integrity_signal (datacore/signal_ladder.json, wikimedia_pageviews_attention, gate2_pass, 2026-09-04). This live board does NOT re-check today's flagged spikes against EDGAR — a spike shown here could be news-driven, per its own caveats[]. No volatility or directional-price claim (the validated study found none at any horizon). NOT tradeable — this is gate 2 (statistical discrimination), not gate 3 (backtested entry/exit); no position sizing or trading decision is made from it. GATE 3 was ATTEMPTED 2026-09-05 and NOT PASSED — see signal_ladder.json. Same freely-resellable CC0 Wikimedia lineage as the attention tool above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/wiki-attention-signal",
      returns_provenance: ["data/wiki-attention-signal"],
    },
    {
      name: "voltrade_dtcc_swaps",
      description: "DTCC Security-Based Swap Data Repository (SBSDR) equity total-return-swap dissemination events, scoped to US-CUSIP/ISIN underliers only: file/source date, today's US-underlier row count, new rows archived since the last poll, total rows archived, and the largest-notional events from the source file's most recent published day (dissemination id, action type, event/effective timestamps, notional amount + currency, underlier id/source/name; a notional at or above the source's dissemination cap is its floor with notional_capped true; the list ranks US-dollar notionals only and notional_mix counts what it leaves out; events archived before 2026-11-27 hold null for a capped notional, and cap_marks counts the vendor days whose capped events are on record by dissemination id, the days still to be read again, and the days that left the vendor before the mark was read). GATE 1 (DATA) PASSED — two independent checksum standards (ISO 6166 ISIN, CUSIP Global Services mod-10) both scored >=99.998% against a pre-stated 99.9% bar on the live file. RAW display — the fresh-large-notional-clustering SIGNAL hypothesis has NOT been gate-2 tested (blocked on accumulating archive depth). SEC-mandated public dissemination (Reg SBSR), informational-use terms, not government-authored — conditional resell.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/dtcc-swaps",
      returns_provenance: ["data/dtcc-swaps"],
    },
    {
      name: "voltrade_fleet_utilization",
      description: "Corporate/LLC fleet utilization: per-owner weekly flight counts and airborne hours, sessionized from VolTradeAI's own aircraft position archive and joined against the FAA aircraft registry entity spine (owners with fewer than 2 airframes excluded). GATE 1 (join accuracy) PASSED — 20/20 stratified hexes matched an independent adsbdb registration exactly. NOT a trading signal — GATE 2 (utilization vs earnings surprise) has NOT been attempted. Owners are FAA REGISTRANTS, not necessarily beneficial owners (trustee/leasing shells hide the real operator); airborne hours are LOWER BOUNDS under adaptive archive sampling; weeks without archive coverage are absent, never zero. Aircraft-archive-derived, ODbL 1.0 share-alike (adsb.lol) lineage, same as the tracks/aircraft and GNSS-integrity-signal tools above.",
      input_schema: {
        type: "object",
        properties: {
          top: { type: "integer", minimum: 1, maximum: 200, default: 50, description: "Max owners returned, ranked by airframe count." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/fleet-utilization?top={top}",
      returns_provenance: ["data/fleet-utilization"],
    },
    {
      name: "voltrade_insider",
      description: "Most-recent SEC EDGAR Form 4 (insider transaction) filings: issuer identity, reporting owner (director/officer/10%-owner flags), and the full derivative/non-derivative transaction table (transaction code, shares, price per share, shares owned after). RAW as-filed display, no predictive claim. GATE 1 (DATA) PASSED — every extracted field hand-checked against filed XML (server/edgarForm4.test.ts). NOT a trading signal — the buy-clustering hypothesis this same parser feeds was GATE 2 KILLED in both directions (code-S sales mirror test and full-8-quarter code-P re-run both reversed the stated prior significantly at 60d). Filings are submitted by the reporting insider/issuer, not SEC-authored, same conditional-resell posture as the earnings-language and 13F-holdings tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/insider",
      returns_provenance: ["data/insider"],
    },
    {
      name: "voltrade_insider_history",
      description: "Accumulated SEC EDGAR Form 4 (insider transaction) filing archive (recording since 2026-07-04; `days` reaches back 90, from/to reaches any window back to the start), merged with the latest poll so the newest filing shows even before its day file is re-read. Paged by whole archive days: `covered` names the days actually read, `truncated` says whether older days in the window were left out, `next` continues the walk — in an earnings season a 2,000-filing page spans only a few days, and the page says so. To ask what was FILED in a range of days, send filed_from/filed_to: filings the 15-minute poll missed are recovered later and stored under the night they were recovered, so an archive-day window does not hold them; a filed-day page lists each filed day with EDGAR's own index count (`edgar_index`) and whether the archive holds every one (`complete`; null means the day is still the poll's sample, which can be well under half). The multi-day companion to voltrade_insider above, which returns only the newest poll cache — same issuer/transaction-table shape and the same conditional-resell posture, not a separate root or a separate license. GATE 1 (DATA) PASSED. NOT a trading signal — the buy-clustering hypothesis this parser feeds was GATE 2 KILLED in both directions.",
      input_schema: {
        type: "object",
        properties: {
          days: { type: "integer", minimum: 1, maximum: 90, default: 30, description: "Legacy lookback window in days ending today (max 90). Ignored when from/to is given." },
          from: { type: "string", description: "Oldest UTC archive day to read, YYYY-MM-DD (clamped to the archive start, 2026-07-04)." },
          to: { type: "string", description: "Newest UTC archive day to read, YYYY-MM-DD (clamped to today). Continue a truncated page by sending the response's `next` query, which sets this to its `next_to`." },
          filed_from: { type: "string", description: "Oldest FILED day to read, YYYY-MM-DD. Sending filed_from or filed_to switches the page to the filed-day window and days/from/to are ignored. Alone, it runs to today." },
          filed_to: { type: "string", description: "Newest FILED day to read, YYYY-MM-DD (clamped to today). Alone, it reads the 30 days ending there. Continue a truncated filed-day page by sending the response's `next` query." },
          limit: { type: "integer", minimum: 1, maximum: 2000, default: 2000, description: "Page cap in filings. Whole days are atomic (archive days, or filed days on a filed-day page), so a page stops BEFORE the day that would exceed it (the newest day is always included whole)." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/insider-history?days={days}&from={from}&to={to}&filed_from={filed_from}&filed_to={filed_to}&limit={limit}",
      returns_provenance: ["data/insider"],
    },
    {
      name: "voltrade_attention",
      description: "Daily Wikimedia pageviews for a curated 23-ticker company-article seed (en.wikipedia, all-access/agent=user) — RAW daily view counts, an attention PROXY, no spike or z-score claim. GATE 1 (DATA) PASSED — 11/11 hand-checked tickers showed pageviews peaking above their own trailing baseline in the [8-K earnings-filing date, +1] window. NOT a trading signal — GATE 2 (does an attention spike lead volume/volatility 1-5d) has NOT been attempted. Computed by the Wikimedia Foundation itself from its own server logs, released CC0 (public domain) — freely resellable, unlike the issuer-authored earnings-language/13F-holdings/insider tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/attention",
      returns_provenance: ["data/attention"],
    },
    {
      name: "voltrade_attention_history",
      description: "Accumulated Wikimedia pageviews archive — the multi-day companion to voltrade_attention above, which returns only the latest poll cache. Same curated 23-ticker seed and RAW daily-view-count shape, same GATE 1 PASSED / GATE 2 NOT-ATTEMPTED status, and the same freely-resellable posture as voltrade_attention — not a separate root or a separate license. No ticker param: the seed-total daily pageview trend log. ticker param: that ticker's own pageview series read directly from the day-archive. Computed by the Wikimedia Foundation itself from its own server logs, CC0 (public domain).",
      input_schema: {
        type: "object",
        properties: {
          days: { type: "integer", minimum: 1, maximum: 90, default: 30, description: "Lookback window in days (max 90)." },
          ticker: { type: "string", description: "Optional ticker from the curated seed — returns that ticker's own pageview series instead of the seed-total trend." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/attention-history?days={days}&ticker={ticker}",
      returns_provenance: ["data/attention"],
    },
    {
      name: "voltrade_cot",
      description: "CFTC Commitments of Traders, disaggregated futures-only: weekly positioning by trader category (producer/merchant, swap, managed-money, other-reportable) across every reported contract market. RAW display, no predictive claim. GATE 1 (DATA) PASSED — 0 rejections across a 156-week backfill (7 symbols). NOT a trading signal — GATE 2's first-pass screen KILLED the positioning-extreme mean-reversion hypothesis on GLD/CORN/SPY/QQQ/TLT/SLV; the one nominal survivor (USO, p=0.0355) fails the Bonferroni multi-comparison bar and was not promoted. US government work product, public domain, freely resellable — unlike the issuer-authored insider/13F-holdings/earnings-language/DTCC tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/cot",
      returns_provenance: ["data/cot"],
    },
    {
      name: "voltrade_cot_history",
      description: "Accumulated CFTC Commitments of Traders weekly archive — the multi-week companion to voltrade_cot above, which returns only the newest poll cache. Default mode returns seed-wide total open interest + market count per archived week; pass code for one market's managed-money net-positioning series across archived weeks, or q to search markets by name/code against the newest archived week (returns matches, not a series). Same disaggregated futures-only shape as voltrade_cot, same GATE 1 PASSED status, and the same GATE 2 KILLED verdict (the positioning-extreme mean-reversion first-pass screen killed GLD/CORN/SPY/QQQ/TLT/SLV; the one nominal survivor, USO, fails the Bonferroni multi-comparison bar) — not a separate root or a separate license. US government work product, public domain, freely resellable.",
      input_schema: {
        type: "object",
        properties: {
          weeks: { type: "integer", minimum: 1, maximum: 90, default: 26, description: "Lookback window in weeks (max 90). Applies to the market-wide trend and to a code's series; not used with q." },
          code: { type: "string", description: "Exact contract market code — returns that market's multi-week series instead of the market-wide trend." },
          q: { type: "string", description: "Substring match against market/commodity name or code — returns matches from the newest archived week only." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/cot-history?weeks={weeks}&code={code}&q={q}",
      returns_provenance: ["data/cot"],
    },
    {
      name: "voltrade_usaspending_contracts",
      description: "Most-recent USAspending.gov federal contract-award transactions (award types A-D, |Transaction Amount| >= $25,000), the 500 largest by size (`returned`) out of the `total` held, each with a precision-first ticker match (persistent UEI cache -> exact SEC company-name match -> award-detail FPDS parent; unmatched rows return tkr:null and must never be guessed). RAW as-seen display, no predictive claim. GATE 1 (recipient->ticker matcher) PASSED. NOT a trading signal — GATE 2 (large award/market-cap ratio predicts better small-cap forward returns) was REJECTED 2026-08-15 (no positive separation at any horizon across an adequately powered n=50/43 split; the one nominally-interesting result was wrong-signed and fails the multi-comparison Bonferroni bar). action_date is the contract's signature date, not an event date — rt (as-seen date) is the only honest event date, and DoD/USACE awards publish roughly 90 days late. US government work product, public domain, freely resellable — same posture as the CFTC COT/FRED/crop-conditions/bank-failures/NRC/attention tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/contracts",
      returns_provenance: ["data/contracts"],
    },
    {
      name: "voltrade_short_volume",
      description: "FINRA Reg SHO daily consolidated (CNMS) short-sale volume: market-wide aggregate short ratio plus a top-ratio list of symbols above a stated total-volume floor. Short-marked EXECUTION volume (a flow proxy), NOT short interest. RAW display, no predictive claim. GATE 1 (DATA) PASSED — 0 rejections across the file's own sum-of-parts identity check. NOT a trading signal — GATE 2's pre-registered first-pass screen FAILED the composite-bar ordering test, and a pre-registered follow-up retest against an unbiased population baseline also failed to clear significance (t=1.303 < crit=2.131) — two consecutive fails on the same window, VERDICT FAIL/INCONCLUSIVE, not a killed hypothesis (would need a disjoint out-of-sample window or a sign reversal). FINRA informational-use terms, not government work product — conditional resell, unlike the CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/short-volume",
      returns_provenance: ["data/short-volume"],
    },
    {
      name: "voltrade_short_volume_history",
      description: "Accumulated FINRA Reg SHO short-volume history (recording since 2026-07-06). The multi-day companion to voltrade_short_volume above, which returns only the latest poll cache — same short-marked EXECUTION-volume shape and the same conditional-resell posture, not a separate root or a separate license. No symbol param: the market-wide agg_short_ratio trend log. symbol param: that ticker's daily short/total-volume ratio series, read directly from the day-archive, for at most the 90 newest trading days. GATE 1 (DATA) PASSED. NOT a trading signal — GATE 2's pre-registered first-pass screen FAILED, and a pre-registered follow-up retest against an unbiased population baseline also failed to clear significance — two consecutive fails, VERDICT FAIL/INCONCLUSIVE.",
      input_schema: {
        type: "object",
        properties: {
          days: { type: "integer", minimum: 1, maximum: 90, default: 30, description: "Lookback window in days (max 90)." },
          symbol: { type: "string", description: "Optional ticker — returns that symbol's daily short-volume ratio series (at most 90 trading days) instead of the market-wide trend." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/short-volume-history?days={days}&symbol={symbol}",
      returns_provenance: ["data/short-volume"],
    },
    {
      name: "voltrade_short_interest",
      description: "FINRA Query API consolidated short interest: semi-monthly per-symbol SETTLEMENT POSITIONS (days-to-cover precomputed by FINRA, top days-to-cover and top position-change% leaderboards) plus the daily Reg SHO threshold list (OTC side). NOT short volume — a flow proxy from a DIFFERENT FINRA route (voltrade_short_volume above); this tool's positions update roughly semi-monthly, not daily. RAW display, no predictive claim. GATE 1 not separately re-tested (same FINRA Query API contract already verified live for the ATS cluster) — GATE 2 has NOT been attempted for this root. Leaderboards floor average daily volume and short/previous-position size (stated in payload, adv_floor/position_floor) to keep near-zero-base percent-change artifacts out. FINRA informational-use terms, not government work product — conditional resell, unlike the CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/short-interest",
      returns_provenance: ["data/short-interest"],
    },
    {
      name: "voltrade_ats_summary",
      description: "FINRA Query API ATS venue summaries: weekly + monthly per-symbol cross-firm ATS/OTC volume leaderboards (top shares/trades/notional, *_SMBL rows only — composition[] states every row granularity mixed in the source partition so nothing ranked here double-counts firm-level rows) plus monthly per-venue ATS block-trading ranks (FINRA-precomputed share/rank). NOT short interest or short volume — a DIFFERENT FINRA Query API dataset covering venue/execution composition, not settlement positions (voltrade_short_interest/voltrade_short_volume above). RAW display, no predictive claim. GATE 1 (DATA) contract live-verified 2026-07-08 — GATE 2 has NOT been attempted for this root (settlement-stress composite hypothesis stays gate-locked). tiers_covered on each summary states exactly which FINRA tiers fed that reading — a partial-tier reading is never implied complete. FINRA informational-use terms, not government work product — conditional resell, unlike the CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/ats-summary",
      returns_provenance: ["data/ats-summary"],
    },
    {
      name: "voltrade_methane_plumes",
      description: "Global Energy Monitor Methane Emitters Tracker (GMET): dated satellite methane-plume detections (CarbonMapper/GHGSat-class providers, as catalogued by GEM), each joined to its nearest catalogued GEM oil/gas-extraction or coal-mine asset within a stated match radius (null when nothing catalogued is that close). RAW display, no predictive claim. GATE 1 (plume detection) is calibrated upstream by GEM/CarbonMapper/GHGSat, effectively trivial to inherit. NOT a trading signal — GATE 2(a) (the proximity join) and 2(b) (per-asset repeat-detection rate) SHIPPED. GATE 2(c) (same-universe base rate) was RUN: FAIL at all 3 horizons (5/20/60d), but on only N=32 events across 8 resolvable tickers with one unrelated bankruptcy-recovery name dominating 74-83% of the result — a DATA-AVAILABILITY-LIMITED fail, not a clean kill. GATE 2(d) (matching operators' own disclosed emissions) is CURRENTLY UNSOURCED, not attempted. nearestAsset is a GEOMETRIC PROXIMITY FACT, not a confirmed or claimed emissions attribution. GEM publishes both source datasets under CC BY 4.0 — freely resellable with attribution, same posture as the CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/methane-plumes",
      returns_provenance: ["data/methane-plumes"],
    },
    {
      name: "voltrade_coal_terminals",
      description: "Global Energy Monitor Global Coal Terminals Tracker: 521 port coal-handling terminals worldwide, each carrying a lifecycle status (Operating/Construction/Proposed/Shelved/Mothballed/Retired/Cancelled), a classified terminal-role bucket (exports/imports/domestic/mixed/unstated — derived by substring-testing GEM's free-text Terminal Type column, NEVER inferring a role the source string does not state), stated capacity (Mt), owner, parent port, and country/region. RAW catalogued display, no predictive claim — this is reference infrastructure data, not wired into any ladder gate (global_energy_monitor is a raw_only root, current_gate 0). GEM publishes this release under CC BY 4.0 — freely resellable with attribution, same posture as the CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/coal-terminals",
      returns_provenance: ["data/coal-terminals"],
    },
    {
      name: "voltrade_coal_mine_features",
      description: "Global Energy Monitor Coal Mine Boundaries and Methane Sources: catalogued mine boundary polygons, ventilation/degasification points, and other mapped mine infrastructure, each carrying GEM's own per-feature id, a feature category/subcategory, a short description, mine name/id, owners, parent company, country, coal grade, and GEM wiki link where GEM states one — rows with no id or no geometry are dropped, never guessed. RAW catalogued geometry, no predictive claim — this is reference infrastructure data, not wired into any ladder gate (global_energy_monitor is a raw_only root, current_gate 0). GEM publishes this release under CC BY 4.0 — freely resellable with attribution, same posture as the coal-terminals/CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/coal-mine-features",
      returns_provenance: ["data/coal-mine-features"],
    },
    {
      name: "voltrade_iron_ore_mines",
      description: "Global Energy Monitor Global Iron Ore Mines Tracker: 949 iron ore mines worldwide, each carrying a lowercase lifecycle operating-status bucket (operating/proposed/mothballed/retired/shelved/cancelled/unknown — a value outside this set is never guessed, it degrades to 'unknown' honestly), stated production for 2022/2023/2024 (thousand tonnes/year), design capacity, total reserves (proven and probable) and total resource (inferred, indicated and measured) tonnage, start/stop dates, owner, parent, and GEM wiki link where GEM states one. RAW catalogued display, no predictive claim — this is reference infrastructure data, not wired into any ladder gate (global_energy_monitor is a raw_only root, current_gate 0). GEM publishes this release under CC BY 4.0 — freely resellable with attribution, same posture as the coal-terminals/coal-mine-features/CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/iron-ore-mines",
      returns_provenance: ["data/iron-ore-mines"],
    },
    {
      name: "voltrade_chemicals",
      description: "Global Energy Monitor Global Chemicals Inventory: 868 chemical plants worldwide, each carrying GEM's catalogued primary/secondary products, a primary feedstock family bucket (coal/natural_gas/petroleum/ngl/low_carbon/other — derived by presence-priority over GEM's free-text semicolon-separated Feedstock column, NEVER inferring a feedstock the row doesn't state), owner, and country/region/municipality. RAW catalogued display, no predictive claim — this is reference infrastructure data, not wired into any ladder gate (global_energy_monitor is a raw_only root, current_gate 0). GEM publishes this release under CC BY 4.0 — freely resellable with attribution, same posture as the coal-terminals/coal-mine-features/iron-ore-mines/CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/chemicals",
      returns_provenance: ["data/chemicals"],
    },
    {
      name: "voltrade_iron_steel_plants",
      description: "Global Energy Monitor Global Iron and Steel Tracker: 1,293 iron and steel plants worldwide, each carrying a classified primary production-technology bucket (bf_bof/dri/eaf/if/other — derived by presence-priority over GEM's free-text semicolon-separated Main production equipment column, NEVER inferring a technology the row doesn't state), product category, workforce size, start/retired/idled dates, owner, parent, SOE status, and country/region/municipality. Each plant's `units` array carries its individual furnaces (joined by plant id from GEM's companion steel-unit-level release, 1,210 of 1,293 plants / 3,554 units total): furnace type (eaf/bof/induction/open_hearth), an 8-value catalogued lifecycle status, current capacity (ttpa), dates, and manufacturer. RAW catalogued display, no predictive claim — this is reference infrastructure data, not wired into any ladder gate (global_energy_monitor is a raw_only root, current_gate 0). GEM publishes this release under CC BY 4.0 — freely resellable with attribution, same posture as the coal-terminals/coal-mine-features/iron-ore-mines/chemicals/CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/iron-steel-plants",
      returns_provenance: ["data/iron-steel-plants"],
    },
    {
      name: "voltrade_lng_shipyards",
      description: "Global Energy Monitor Global LNG Carrier Tracker, AGGREGATED BY SHIPBUILDING YARD (32 yards, 1,125 located carriers) — NEVER a per-carrier point layer: the release's only per-carrier coordinate is where the ship was BUILT, not its current position, and live-verification this thread found exactly 32 distinct yard coordinates across 1,125 located carriers with one shipbuilder per coordinate, so plotting all 1,143 rows would either stack ~1,100 invisible duplicates or falsely imply 1,143 distinct vessel positions. Each row carries the shipbuilder, country, carrier counts by lifecycle status (active/on_order/proposed/other), and summed nameplate capacity (cbm) of carriers with a known capacity. RAW catalogued display, no predictive claim — this is reference infrastructure data, not wired into any ladder gate (global_energy_monitor is a raw_only root, current_gate 0). GEM publishes this release under CC BY 4.0 — freely resellable with attribution, same posture as the coal-terminals/coal-mine-features/iron-ore-mines/chemicals/iron-steel-plants/CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/lng-shipyards",
      returns_provenance: ["data/lng-shipyards"],
    },
    {
      name: "voltrade_steel_raw_materials",
      description: "Global Energy Monitor Production-Consumption of Met Coal & Iron Ore by Steel Industry: national met-coal/iron-ore mining and pig-iron/DRI production-consumption balance, one row per country (met coal mined, iron ore mined, met coal/iron ore consumed by pig-iron vs. DRI route, pig iron and DRI produced — all in thousand tonnes/year, ttpa). RAW catalogued country-level ACCOUNTING STATISTIC, no predictive claim — this is reference infrastructure data, not wired into any ladder gate (global_energy_monitor is a raw_only root, current_gate 0). GENUINELY DIFFERENT SHAPE from the rest of the GEM family: no per-facility coordinates, so this tool also returns a country-choropleth GeoJSON (joined by name onto the vendored Natural Earth 1:110m admin0 boundaries); a reported 0 is GEM's own figure and is kept distinct from an unreported country (has_data:false), never conflated. GEM publishes this release under CC BY 4.0 — freely resellable with attribution, same posture as the coal-terminals/coal-mine-features/iron-ore-mines/chemicals/iron-steel-plants/lng-shipyards/CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/steel-raw-materials",
      returns_provenance: ["data/steel-raw-materials"],
    },
    {
      name: "voltrade_jodi_oil_stocks",
      description: "JODI World Primary database TOTCRUDE closing-stock levels: latest reported crude-oil closing stock level (thousand barrels) per reporting area, with the prior period and its delta, sorted by level descending. Each row carries its OWN reporting period — per-area staleness (some areas stopped reporting TOTCRUDE years ago) is never smoothed over. RAW self-reported display, no predictive claim. GATE 1 (DATA) PASSED — reconciles against EIA within 1.2%. NOT a trading signal — GATE 2 (a pre-registered non-OECD stock-build composite vs. BNO/USO forward returns) was KILLED: none of 4 pre-registered comparisons cleared even an uncorrected 0.05 bar. JODI data are free with acknowledgment — freely resellable with attribution, same posture as the CFTC COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools above.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/jodi-oil-stocks",
      returns_provenance: ["data/jodi-oil-stocks"],
    },
    {
      name: "voltrade_un_comtrade",
      description: "UN Comtrade USA bilateral goods-trade archive: latest reported period per partner (China/Mexico/Canada/Japan/Germany/South Korea) — imports CIF, exports FOB, computed trade balance, and the prior-period import delta, sorted by import value descending. RAW self-reported display, no predictive claim. GATE 1 (DATA) PASSED 2026-09-07 — every partner's CIF import value reconciles against FRED's independent Census-Bureau customs-basis import series within a stable, narrow CIF/customs offset band (means 1.01-1.06, stdev<=0.0097, n=21 months each). NOT a trading signal — GATE 2 (SIGNAL) not attempted, this root was flagged too lagged for direct alpha, structural-thesis input only. UN Comtrade's own terms are free with citation but do not permit bulk redistribution of the raw database — conditional resell, same posture as the issuer-authored Form 4/13F/DTCC and informational-use-terms OCC/Cboe/FINRA tools above, NOT freely resellable like the JODI/CFTC-COT/USAspending/FRED/crop-conditions/bank-failures/NRC/attention/methane-plume tools.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/data/un-comtrade",
      returns_provenance: ["data/un-comtrade"],
    },
    {
      name: "voltrade_flight_restrictions_history",
      description: "Record of US temporary flight restrictions (TFRs): which notices appeared on and which left the FAA's public list (tfr.faa.gov), from VolTradeAI's own reads of that list every 30 minutes, recording since 2026-11-22. The FAA's list shows only what is listed now; this is the history of it. Each event has kind 'listed' or 'left', the two reads the change fell between (prev_read, seen; a gap much over 30 minutes means the server or tfr.faa.gov was down in between), the notice number, the FAA's own type, facility, state and description, and the period the notice itself published. `days` says for each UTC day whether it was recorded at all: a day with recorded false has no data, which is not the same as no changes. Notices already listed when recording began are counted per day (already_listed) and are not events. US only; a changed restriction is a new notice number, so it reads as one 'left' and one 'listed' with nothing linking them; outlines and notice text are not returned. RAW record, NOT a trading signal: nothing derived from it has been tested (NOT been gate-2 tested). Not for flight planning or any operational use.",
      input_schema: {
        type: "object",
        properties: {
          days: { type: "integer", minimum: 1, maximum: 31, default: 7, description: "How many UTC days back from today to read (max 31). At most 500 events are returned, newest first; events_cut counts older ones left out." },
        },
        required: [],
      },
      endpoint: "GET /api/v1/data/flight-restrictions-history?days={days}",
      returns_provenance: ["data/flight-restrictions-history"],
    },
    {
      name: "voltrade_signals",
      description: "Signals PRODUCT catalog: every root VolTradeAI's validation ladder (datacore/signal_ladder.json) records as having passed gate 2 (SIGNAL — statistical discrimination on out-of-sample data, no trading involved) — one row each with the product name, what it measures, the EXACT channel gate 2 validated and nothing wider, a live headline with its own generated_at and state (live / warming_up / unavailable), cadence, the row's own license posture, and the keyed endpoint serving that signal's full board (today voltrade_gnss_integrity_signal and voltrade_wiki_attention_signal); plus in_validation (gate2_pending roots — NOT products), unwired (validated roots missing a product surface — must be empty, CI-pinned) and the five gate definitions. Use this first to learn WHICH signals are validated and under what channel, then call the row's own tool for the full board. NOT tradeable: every row is gate 2, not gate 3 (backtested entry/exit) — tradeable is false on each row and the bot trades none of it. Composition over existing endpoints, no new computation. Catalog mark = the strictest posture among the rows (share-alike today); each row's license field is authoritative for that row.",
      input_schema: { type: "object", properties: {}, required: [] },
      endpoint: "GET /api/v1/signals",
      returns_provenance: ["signals"],
    },
  ];
  return {
    version: "v1",
    format: "Anthropic tool use. Send each tool's name, description and input_schema to the model; endpoint and returns_provenance are for the code that makes the call. Add ?format=openai or ?format=mcp for the other two shapes.",
    base_url: baseUrl,
    auth: "Send x-api-key on every call (any free account can make a preview key on /apikeys). This spec is public; the data behind each tool requires a key.",
    ground_truth_note: "Every tool returns observed, archived measurements carrying provenance and a generated_at timestamp — built to ground AI agents in what is physically true rather than model-generated plausibility.",
    tools,
    license_marks: LICENSE_MARKS,
    excluded_gated: apiMeta().coming_gated,
    disclaimer: apiMeta().disclaimer,
  };
}

export const TOOL_FORMATS = ["anthropic", "openai", "mcp"] as const;
export type ToolFormat = (typeof TOOL_FORMATS)[number];

/** ?format= as sent; "anthropic" when it was left out, null when it names no format. */
export function toolFormat(raw: unknown): ToolFormat | null {
  if (raw === undefined || raw === "") return "anthropic";
  return TOOL_FORMATS.find((f) => f === String(raw).toLowerCase()) ?? null;
}

/** OpenAI takes at most 1,024 characters here: cut after a whole sentence, and say where the rest is. */
const OPENAI_TEXT_MAX = 1024;
export function openAiDescription(text: string): string {
  if (text.length <= OPENAI_TEXT_MAX) return text;
  const more = " Shortened; read the full notes at /developers before relying on it.";
  const head = text.slice(0, OPENAI_TEXT_MAX - more.length);
  const end = head.lastIndexOf(". ");
  return `${end > 0 ? head.slice(0, end + 1) : head}${more}`;
}

/** The same tools in OpenAI's or MCP's shape. The address each tool calls moves to `endpoints`, by tool name. */
export function agentToolsAs(format: Exclude<ToolFormat, "anthropic">, baseUrl?: string) {
  const { tools, format: _own, ...rest } = agentToolSpec(baseUrl);
  return {
    ...rest,
    format,
    endpoints: Object.fromEntries(tools.map((t) => [t.name, t.endpoint])),
    tools: tools.map((t) => format === "mcp"
      ? { name: t.name, description: t.description, inputSchema: t.input_schema }
      : { type: "function", function: { name: t.name, description: openAiDescription(t.description), parameters: t.input_schema } }),
  };
}

/** Per-tool response `data` schemas — the field-level counterpart to
 *  RESPONSE_DATA_SCHEMAS's neighbor `input_schema` (request params).
 *  DELIBERATELY INCOMPLETE: a tool only gets an entry here once its route
 *  handler's own JSON construction in routes.ts (or, for a handful, an
 *  imported response TYPE) was read this session and its top-level fields
 *  confirmed — never guessed from the tool name or a sibling endpoint's
 *  shape. A field's TYPE is stated only when the read source made it
 *  unambiguous (an explicit `.length`/`.map`/`.filter`/`.slice` call proves
 *  "array"; an `Iso` date-stamp construction or a `report_date`/`_date`
 *  string literal proves "string"); every other field is left as `{}`
 *  (JSON-Schema's "matches anything") rather than typed by inference — the
 *  same "never fabricate" discipline this module already applies to
 *  license/gate claims. Endpoints branch on query params (the `*-history`
 *  companions, cot-history's `?code=`/`?q=` modes) list every branch's
 *  fields as optional properties on one object rather than a fabricated
 *  `oneOf` split this session can't verify is exhaustive. Every one of the
 *  37 live tools now has an entry (the last 5 — get_track, get_graph,
 *  archive/secftd/midas stats — were read field-by-field this session);
 *  a future new tool without an entry still falls back to openApiSpec()'s
 *  generic `{type:"object"}` until it, too, is read and added. */
const ARR = { type: "array", items: {} } as const;
const STR = { type: "string" } as const;
const INT = { type: "integer" } as const;
const BOOL = { type: "boolean" } as const;
const ANY = {} as const;
/** Present and true when a restart is still serving the last saved copy; generated_at says how old it is. */
const SAVED = { type: "boolean", description: "True when this is the last copy saved before a restart; generated_at gives its age. Left out otherwise." } as const;
function dataObj(properties: Record<string, unknown>, required: string[] = []): Record<string, unknown> {
  return { type: "object", properties, required };
}
export const RESPONSE_DATA_SCHEMAS: Record<string, Record<string, unknown>> = {
  voltrade_port_dwell_stats: dataObj({ kind: STR, source: STR }, ["kind", "source"]),
  voltrade_shadow_fleet_stats: dataObj({
    kind: STR, source: STR,
    zones: { type: "array", items: dataObj({ id: ANY, name: ANY }) },
  }, ["kind", "source", "zones"]),
  voltrade_plant_operations_stats: dataObj({
    state: STR, year: INT, quarter: INT, unit_days: INT, key_mode: STR, facilities: ANY,
  }, ["state", "year", "quarter", "unit_days", "key_mode", "facilities"]),
  voltrade_occ_volume_stats: dataObj({
    report_date: STR, underlyings: ANY, count: INT, top: ARR,
  }, ["report_date", "count", "top"]),
  voltrade_earnings_language: dataObj({ count: INT, filings: ARR }, ["count", "filings"]),
  // `days` is null when the window came from from/to; `covered` is the set of
  // archive days actually read in full; `next` is a query string or null.
  voltrade_earnings_language_history: dataObj({
    days: ANY, window: dataObj({ from: STR, to: STR }, ["from", "to"]), covered: dataObj({ from: STR, to: STR }, ["from", "to"]),
    truncated: BOOL, next: ANY, max_filings: INT, days_scanned: INT, archive_start: STR, text_omitted: BOOL, malformed_lines: INT, count: INT, filings: ARR,
  }, ["window", "covered", "truncated", "count", "filings"]),
  voltrade_appstore_rankings: dataObj({ from_saved: SAVED, count: INT, records: ARR }, ["count", "records"]),
  // branches on ?ticker= (single-app series) vs. no query (watchlist-wide trend).
  voltrade_appstore_rankings_history: dataObj({ ticker: STR, days: INT, count: INT, note: STR, series: ARR, today: ANY, trend: ARR }),
  voltrade_github_activity: dataObj({ count: INT, records: ARR }, ["count", "records"]),
  // branches on ?ticker= (single-org series) vs. no query (watchlist-wide trend).
  voltrade_github_activity_history: dataObj({ ticker: STR, weeks: INT, count: INT, note: STR, series: ARR, today: ANY, trend: ARR }),
  voltrade_crop_conditions: dataObj({ latest_week: STR, count: INT, rows: ARR }, ["latest_week", "count", "rows"]),
  // branches on ?commodity= (single-commodity raw rows) vs. no query (both-commodity pivoted trend).
  voltrade_crop_conditions_history: dataObj({ commodity: STR, weeks: INT, count: INT, note: STR, rows: ARR, trend: ARR }),
  voltrade_vix_term_structure: dataObj({ latest: ANY, recent: ANY }),
  voltrade_nrc_reactor_status: dataObj({
    date: STR, count: INT, rows: ARR, plantCount: INT, plants: ARR,
  }, ["date", "count", "rows", "plantCount", "plants"]),
  voltrade_thirteenf_holdings: dataObj({ count: INT, focused_cap: INT, filings: ARR }, ["count", "focused_cap", "filings"]),
  // same page contract as voltrade_insider_history / voltrade_earnings_language_history
  // (server/filingHistoryPage.ts): `days` null when the window came from from/to.
  voltrade_thirteenf_holdings_history: dataObj({
    days: ANY, window: dataObj({ from: STR, to: STR }, ["from", "to"]), covered: dataObj({ from: STR, to: STR }, ["from", "to"]),
    truncated: BOOL, next: ANY, max_filings: INT, days_scanned: INT, archive_start: STR, malformed_lines: INT, count: INT, focused_cap: INT, filings: ARR,
    // window_by: "archive_day" | "filed_day". The rest are present on a filed-day page only.
    window_by: STR, archive_days_read: INT, omitted: INT, complete_days: INT,
    filed_days: { type: "array", items: dataObj({ day: STR, filings: INT, omitted: INT, edgar_index: ANY, complete: ANY, checked_at: ANY }, ["day", "filings", "omitted"]) },
  }, ["window_by", "window", "covered", "truncated", "count", "focused_cap", "filings"]),
  voltrade_fred_macro: dataObj({ count: INT, series: ARR }, ["count", "series"]),
  voltrade_eu_macro: dataObj({ count: INT, series: ARR }, ["count", "series"]),
  voltrade_bank_failures: dataObj({ from_saved: SAVED, count: INT, failures: ARR }, ["count", "failures"]),
  voltrade_clinical_trials: dataObj({ from_saved: SAVED, tracked: INT, count: INT, events: ARR }, ["count", "events"]),
  voltrade_fda_events: dataObj({ count: INT, events: ARR }, ["count", "events"]),
  voltrade_border_waits: dataObj({ count: INT, note: STR, waits: ARR }, ["count", "waits"]),
  voltrade_fmcsa_oos: dataObj({ from_saved: SAVED, count: INT, note: STR, orders: ARR }, ["count", "orders"]),
  voltrade_rail_traffic: dataObj({
    latestWeek: STR, priorWeek: ANY, weeksArchived: INT, railroadsReporting: INT, systemLatestWeekCarloads: INT,
    systemIntermodalLatestWeekCarloads: INT, systemNonIntermodalLatestWeekCarloads: INT, archiveBuiltAt: STR, note: STR,
    commodities: ARR, railroads: ARR,
  }, ["latestWeek", "weeksArchived", "commodities", "railroads"]),
  voltrade_dts: dataObj({ record_date: STR, count: INT, note: STR, lines: ARR }, ["record_date", "count", "lines"]),
  voltrade_tff: dataObj({ report_date: STR, count: INT, note: STR, markets: ARR }, ["report_date", "count", "markets"]),
  voltrade_treasury_auctions: dataObj({ count: INT, auctions: ARR }, ["count", "auctions"]),
  // gnssIntegritySignal.ts's own GnssIntegritySignalSummary interface — the
  // one tool here where the FULL nested shape (not just top-level keys) was
  // read and is stable/typed at the source, not reconstructed from a route
  // handler's inline object literal.
  voltrade_gnss_integrity_signal: dataObj({
    kind: STR, root_id: STR, generated_at: STR,
    gate: dataObj({ current_gate: INT, status: STR }, ["current_gate", "status"]),
    verdict: STR,
    bands: { type: "array", items: dataObj({
      band: STR, candidate_k: INT, candidate_n: INT, control_rate: ANY, expected_under_null: ANY,
      p_value: ANY, elevated: { type: "boolean" }, expected_to_elevate: { type: "boolean" },
    }) },
    region: dataObj({ candidate_bbox: ARR, candidate_label: STR, control_bbox: ARR, control_label: STR }),
    freshness: ANY, methodology_note: STR, caveats: ARR, license: dataObj({ source: STR, note: STR }),
  }, ["kind", "root_id", "generated_at", "gate", "verdict", "bands", "region", "methodology_note", "caveats", "license"]),
  // wikiAttentionSignal.ts's own WikiAttentionSignalSummary interface — the
  // full nested shape (tickers[]/validated_effect), same discipline as
  // voltrade_gnss_integrity_signal above.
  voltrade_wiki_attention_signal: dataObj({
    kind: STR, root_id: STR, generated_at: STR,
    gate: dataObj({ current_gate: INT, status: STR, channel: STR }, ["current_gate", "status", "channel"]),
    z_threshold: ANY, trailing_window_days: INT, min_baseline_days: INT,
    tickers: { type: "array", items: dataObj({
      ticker: STR, article: STR, cap_tier: STR, latest_date: ANY, current_views: ANY,
      baseline_mean: ANY, baseline_days: INT, baseline_complete: { type: "boolean" }, z_score: ANY,
      spike: { type: "boolean" },
    }) },
    spike_count: INT,
    validated_effect: dataObj({
      study_date: STR, bonferroni_alpha: ANY,
      small_mid: { type: "array", items: dataObj({
        horizon_days: INT, mean_ratio: ANY, baseline_ratio: ANY, p_value: ANY,
      }) },
      mega: { type: "array", items: dataObj({
        horizon_days: INT, mean_ratio: ANY, baseline_ratio: ANY, p_value: ANY,
      }) },
    }, ["study_date", "bonferroni_alpha", "small_mid", "mega"]),
    methodology_note: STR, caveats: ARR, license: dataObj({ source: STR, note: STR }),
  }, ["kind", "root_id", "generated_at", "gate", "z_threshold", "trailing_window_days", "min_baseline_days",
      "tickers", "spike_count", "validated_effect", "methodology_note", "caveats", "license"]),
  voltrade_dtcc_swaps: dataObj({
    file_date: STR, source_date: STR, us_underlier_rows_today: INT, new_rows_archived: INT, total_archived: INT,
    top_rows: { type: "array", items: dataObj({
      dissemination_id: ANY, action_type: ANY, event_timestamp: ANY, effective_date: ANY, notional_amount: ANY,
      notional_capped: ANY, notional_currency: ANY, underlier_id: ANY, underlier_id_source: ANY, underlier_name: ANY,
    }) },
    notional_cap_usd: INT,
    notional_mix: dataObj({ usd: INT, usd_capped: INT, other_currency: INT, over_cap_unmarked: INT, blank: INT }),
  }, ["file_date", "source_date", "us_underlier_rows_today", "new_rows_archived", "total_archived", "top_rows"]),
  voltrade_fleet_utilization: dataObj({ owners_total: INT, count: INT, note: STR, owners: ARR }, ["owners_total", "count", "owners"]),
  voltrade_insider: dataObj({ count: INT, filings: ARR }, ["count", "filings"]),
  // `days` is null when the window came from from/to; `covered` is the set of
  // archive days actually read in full; `next` is a query string or null —
  // the same page contract as voltrade_earnings_language_history below
  // (server/filingHistoryPage.ts), minus the exhibit-text switch.
  voltrade_insider_history: dataObj({
    days: ANY, window: dataObj({ from: STR, to: STR }, ["from", "to"]), covered: dataObj({ from: STR, to: STR }, ["from", "to"]),
    truncated: BOOL, next: ANY, max_filings: INT, days_scanned: INT, archive_start: STR, malformed_lines: INT, count: INT, filings: ARR,
    // window_by: "archive_day" | "filed_day". The rest are present on a filed-day page only.
    window_by: STR, archive_days_read: INT, omitted: INT, complete_days: INT,
    filed_days: { type: "array", items: dataObj({ day: STR, filings: INT, omitted: INT, edgar_index: ANY, complete: ANY, checked_at: ANY }, ["day", "filings", "omitted"]) },
  }, ["window_by", "window", "covered", "truncated", "count", "filings"]),
  voltrade_attention: dataObj({ date: STR, seed_size: INT, count: INT, note: STR, tickers: ARR }, ["date", "seed_size", "count", "tickers"]),
  // branches on ?ticker= (single-series) vs. no query (seed-wide trend) —
  // every field from both branches listed, none required (present depends
  // on which branch a given call takes).
  voltrade_attention_history: dataObj({
    ticker: STR, article: ANY, days: INT, count: INT, note: STR, series: ARR, today: ANY, trend: ANY,
  }),
  voltrade_cot: dataObj({ report_date: STR, count: INT, note: STR, markets: ARR }, ["report_date", "count", "markets"]),
  // branches on ?code= (one market's series) / ?q= (search) / neither
  // (seed-wide trend) — all three branches' fields listed, none required.
  voltrade_cot_history: dataObj({
    code: STR, weeks: INT, count: INT, note: STR, series: ARR, query: STR, matches: ANY, today: ANY, trend: ANY,
  }),
  voltrade_usaspending_contracts: dataObj({ count: INT, total: INT, returned: INT, note: STR, contracts: ARR }, ["count", "total", "returned", "note", "contracts"]),
  voltrade_short_volume: dataObj({
    date: STR, symbols: ANY, agg_short_ratio: ANY, floor_total_vol: ANY, top_cap: ANY, note: STR, top_ratio: ANY,
  }, ["date", "note"]),
  // branches on ?symbol= (one symbol's series) vs. no query (market-wide trend).
  voltrade_short_volume_history: dataObj({ symbol: STR, days: INT, count: INT, note: STR, series: ARR, today: ANY, trend: ANY }),
  voltrade_short_interest: dataObj({
    settlement_date: { type: "string", nullable: true }, si_records: INT, si: ANY, threshold: ANY, note: STR,
  }, ["si_records", "note"]),
  voltrade_ats_summary: dataObj({ weekly: ANY, monthly: ANY, blocks: ANY, note: STR }, ["note"]),
  voltrade_methane_plumes: dataObj({
    count: INT, matchedCount: INT, ambiguousCount: INT, note: STR, plumes: ARR,
  }, ["count", "matchedCount", "ambiguousCount", "note", "plumes"]),
  // server/gemCoalTerminals.ts's CoalTerminalsResult: a static reference
  // registry (no warming_up cache-miss state once datacore/gem/coal_terminals.json
  // is checked in — same shape family as voltrade_jodi_oil_stocks/voltrade_un_comtrade
  // below, not the poller-backed voltrade_methane_plumes/voltrade_dtcc_swaps above).
  voltrade_coal_terminals: dataObj({
    count: INT, attribution: STR, license: STR, release: ANY, note: STR, terminals: ARR,
  }, ["count", "attribution", "license", "note", "terminals"]),
  // server/gemCoalMineFeatures.ts's CoalMineFeaturesResult: same static
  // reference shape family as voltrade_coal_terminals above (release read
  // off hit.buildVersion, attribution/license hardcoded since the source
  // file carries no top-level provenance object — see the module's own
  // header comment), features carrying raw GeoJSON geometry.
  voltrade_coal_mine_features: dataObj({
    count: INT, attribution: STR, license: STR, release: ANY, note: STR, features: ARR,
  }, ["count", "attribution", "license", "note", "features"]),
  // server/gemIronOreMines.ts's IronOreMinesResult/IronOreMine: same static
  // reference shape family as voltrade_coal_terminals/voltrade_coal_mine_
  // features above. Each mine row's own field list read directly off the
  // IronOreMine interface (id/name/status/statusRaw required by
  // normalizeIronOreMines' own drop-not-infer rule; every tonnage/date/
  // owner/parent/wiki field is `| null`, so ANY not required).
  voltrade_iron_ore_mines: dataObj({
    count: INT, attribution: STR, license: STR, release: ANY, note: STR,
    mines: { type: "array", items: dataObj({
      id: STR, name: STR, status: STR, statusRaw: ANY, country: ANY, region: ANY, municipality: ANY,
      subnationalUnit: ANY, coordinateAccuracy: ANY, production2024Kt: ANY, production2023Kt: ANY,
      production2022Kt: ANY, designCapacityKt: ANY, totalReservesKt: ANY, totalResourceKt: ANY,
      startDate: ANY, stopDate: ANY, owner: ANY, parent: ANY, wiki: ANY,
      lat: { type: "number" }, lon: { type: "number" },
    }, ["id", "name", "status", "lat", "lon"]) },
  }, ["count", "attribution", "license", "note", "mines"]),
  // server/gemChemicals.ts's ChemicalPlantsResult/ChemicalPlant: same static
  // reference shape family as voltrade_coal_terminals/voltrade_coal_mine_
  // features/voltrade_iron_ore_mines above. Each plant row's own field list
  // read directly off the ChemicalPlant interface (id/name/feedstockFamily
  // required by normalizeChemicalPlants' own drop-not-infer rule; every
  // other product/location/owner field is `| null`, so ANY not required).
  voltrade_chemicals: dataObj({
    count: INT, attribution: STR, license: STR, release: ANY, note: STR,
    plants: { type: "array", items: dataObj({
      id: STR, name: STR, feedstockFamily: STR, feedstockRaw: ANY, primaryProducts: ANY,
      secondaryProducts: ANY, country: ANY, region: ANY, municipality: ANY, subnationalUnit: ANY,
      coordinateAccuracy: ANY, owner: ANY, wiki: ANY,
      lat: { type: "number" }, lon: { type: "number" },
    }, ["id", "name", "feedstockFamily", "lat", "lon"]) },
  }, ["count", "attribution", "license", "note", "plants"]),
  // server/gemIronSteelPlants.ts's IronSteelPlantsResult/IronSteelPlant: same
  // static reference shape family as voltrade_coal_terminals/voltrade_coal_
  // mine_features/voltrade_iron_ore_mines/voltrade_chemicals above. Each
  // plant row's own field list read directly off the IronSteelPlant
  // interface (id/name/technology required by normalizeIronSteelPlants' own
  // drop-not-infer rule; every other product/location/owner/date field is
  // `| null`, so ANY not required).
  voltrade_iron_steel_plants: dataObj({
    count: INT, attribution: STR, license: STR, release: ANY, note: STR,
    plants: { type: "array", items: dataObj({
      id: STR, name: STR, technology: STR, technologyRaw: ANY, categorySteelProduct: ANY,
      country: ANY, region: ANY, municipality: ANY, subnationalUnit: ANY, coordinateAccuracy: ANY,
      workforceSize: ANY, startDate: ANY, retiredDate: ANY, idledDate: ANY, owner: ANY, parent: ANY,
      soeStatus: ANY, wiki: ANY,
      lat: { type: "number" }, lon: { type: "number" },
      // Furnace-level detail joined from steel_units.json, keyed by plant id
      // (server/gemIronSteelPlants.ts's SteelFurnaceUnit) — [] when none
      // joined, never absent, so a schema-consuming client never needs an
      // existence check.
      units: { type: "array", items: dataObj({
        plantId: STR, unitId: STR, name: ANY, furnaceType: STR, status: STR,
        capacityTtpa: ANY, startDate: ANY, retiredDate: ANY, manufacturer: ANY,
      }, ["plantId", "unitId", "furnaceType", "status"]) },
    }, ["id", "name", "technology", "lat", "lon", "units"]) },
  }, ["count", "attribution", "license", "note", "plants"]),
  // server/gemLngCarriers.ts's LngShipyard — AGGREGATED by shipyard, not one
  // row per carrier (see the module's own honesty-framing header comment).
  // id/shipbuilder/lat/lon/carrierCount required (present on every aggregated
  // group by construction); country/coordinateAccuracy/totalCapacityCbm are
  // `| null` per the module's own drop-not-infer rule.
  voltrade_lng_shipyards: dataObj({
    count: INT, totalCarriers: INT, attribution: STR, license: STR, release: ANY, note: STR,
    shipyards: { type: "array", items: dataObj({
      id: STR, shipbuilder: STR, country: ANY, coordinateAccuracy: ANY,
      carrierCount: INT, activeCount: INT, onOrderCount: INT, proposedCount: INT, otherCount: INT,
      totalCapacityCbm: ANY, knownCapacityCount: INT,
      lat: { type: "number" }, lon: { type: "number" },
    }, ["id", "shipbuilder", "carrierCount", "lat", "lon"]) },
  }, ["count", "totalCarriers", "attribution", "license", "note", "shipyards"]),
  // server/gemSteelRawMaterials.ts's CountryBalanceResult — a COUNTRY-level
  // accounting balance sheet, not a per-facility row (see the module's own
  // header comment). Every CountryBalance field beyond `country` is
  // `| null` per the module's own drop-not-infer rule (GEM's "unknown"
  // sentinel and any non-numeric value degrade to null, never guessed).
  // `geojson` carries the country-choropleth join (admin0 FeatureCollection,
  // `has_data`/ttpa fields on each feature's properties); `matchedCountries`/
  // `unmatchedCountries` are the join's own counts, same as the RAW route.
  voltrade_steel_raw_materials: dataObj({
    count: INT, attribution: STR, license: STR, release: ANY, note: STR,
    balances: { type: "array", items: dataObj({
      country: STR, metCoalMinedTtpa: ANY, ironOreMinedTtpa: ANY,
      metCoalConsumedPigIronTtpa: ANY, ironOreConsumedPigIronTtpa: ANY,
      ironOreConsumedDriTtpa: ANY, ironOreConsumedTotalTtpa: ANY,
      pigIronProducedTtpa: ANY, driProducedTtpa: ANY,
    }, ["country"]) },
    geojson: ANY, matched_countries: INT, unmatched_countries: INT,
  }, ["count", "attribution", "license", "note", "balances"]),
  voltrade_jodi_oil_stocks: dataObj({
    product: STR, archiveLatestPeriod: ANY, seriesCount: INT, countriesReporting: ANY, note: STR, rows: ARR,
  }, ["product", "seriesCount", "note", "rows"]),
  // server/unComtrade.ts's UnComtradeView: one row per reporting partner,
  // each carrying its own latest period (never zero-filled to match another
  // partner's cadence) — see the type's own header comment.
  voltrade_un_comtrade: dataObj({
    reporter: STR, cmdCode: STR, archiveLatestPeriod: ANY, partnerCount: INT, note: STR,
    rows: { type: "array", items: dataObj({
      partnerCode: INT, partnerName: STR, period: STR, importsCifUsd: ANY, exportsFobUsd: ANY,
      tradeBalanceUsd: ANY, priorPeriod: ANY, priorImportsCifUsd: ANY, importsDeltaPct: ANY,
    }, ["partnerCode", "partnerName", "period"]) },
  }, ["reporter", "partnerCount", "note", "rows"]),
  // apiTrack.ts's trackAnswer(); each point is datacoreArchive.ts's
  // recentTrackCached()'s own declared return type
  // `Array<{ t: number; la: number; lo: number; al?: number }>`.
  voltrade_get_track: dataObj({
    id: STR, kind: STR, hours: INT,
    window: { ...dataObj({ from: INT, to: INT }, ["from", "to"]), description: "What was read, unix seconds. Shorter than `hours` when the archive read starts later." },
    count: INT, max_points: INT,
    truncated: { type: "boolean", description: "True when the 500-position limit was reached, so older positions in the window may be missing." },
    note: STR,
    points: { type: "array", items: dataObj({
      t: { type: "integer", description: "Unix seconds, UTC." },
      la: { type: "number", description: "Latitude, degrees." },
      lo: { type: "number", description: "Longitude, degrees." },
      al: { type: "number", description: "Altitude, metres. Aircraft only; left out on the ground or when it was not sent." },
    }, ["t", "la", "lo"]) },
    other_transmitters: { type: "array", items: dataObj({ points: ARR, count: INT, from: INT, to: INT }, ["points", "count", "from", "to"]), description: "Vessels only: positions from another transmitter using the same MMSI." },
    sanity: { type: "object", description: "Vessels only: which positions were left out and why." },
  }, ["id", "kind", "hours", "window", "count", "max_points", "truncated", "points"]),
  // datacoreArchive.ts's archiveStats() without its folder path: `kinds` is a per-archive-directory
  // dict keyed by whatever kind names exist on disk (not a fixed set), so
  // it's additionalProperties rather than a named property list; oldest/
  // newest are `string | null` in the found-dir branch and ABSENT entirely
  // in the missing-dir branch, so they stay ANY/not-required rather than a
  // fabricated "always a string" claim.
  voltrade_archive_stats: dataObj({
    kinds: { type: "object", additionalProperties: dataObj({ files: INT, bytes: INT, oldest: ANY, newest: ANY }, ["files", "bytes"]) },
    totalBytes: INT,
  }, ["kinds", "totalBytes"]),
  // routes.ts's `v1Envelope("replay/window", out.body, ...)` where out.body is
  // replayWindow.ts's exported ReplayManifest / LayerManifest (read
  // 2026-12-05); server/replayWindow.test.ts pins these keys to a built one.
  voltrade_replay_window: dataObj({
    kind: STR,
    window: dataObj({ from: INT, to: INT, defaulted: BOOL, max_span_sec: INT }, ["from", "to", "defaulted", "max_span_sec"]),
    bbox: { type: "array", items: { type: "number" } }, zoom: { type: "number" }, step_sec: ANY,
    layers: { type: "array", items: dataObj({
      layer: STR, label: STR, grain: { type: "string", enum: ["hour", "day"] },
      coverage: { type: "string", enum: ["known", "unknown"] },
      status: { type: "string", enum: ["full", "partial", "none", "unknown"] },
      source: dataObj({ endpoint: STR, reads: { type: "string", enum: ["window", "instant"] }, tiers_read: ARR, provenance: STR }, ["endpoint", "reads", "tiers_read", "provenance"]),
      holds: ANY,
      units: dataObj({ past: INT, held: INT, local: INT, r2: INT, missing: INT, expired: INT, future: INT }, ["past", "held", "local", "r2", "missing", "expired", "future"]),
      gaps: { type: "array", items: dataObj({ from: INT, to: INT, reason: { type: "string", enum: ["missing", "expired"] } }, ["from", "to", "reason"]) },
      gaps_total: INT, note: STR,
    }, ["layer", "label", "grain", "coverage", "status", "source", "holds", "units", "gaps", "gaps_total"]) },
    generated_at: STR, how_to_read: STR,
  }, ["kind", "window", "bbox", "zoom", "step_sec", "layers", "generated_at", "how_to_read"]),
  // routes.ts's `v1Envelope("disruptions", out.body, ...)` where out.body is
  // disruptionEvents.ts's exported DisruptionsAnswer (2026-12-06).
  voltrade_disruptions: dataObj({
    kind: STR, from: INT, to: INT,
    events: { type: "array", items: dataObj({
      id: STR, rule: { type: "string", enum: ["gnss_onset", "strait_drop", "faa_program"] }, rule_version: INT,
      kind: STR, start: INT, start_basis: STR, end: ANY, end_basis: STR, label: STR,
      bbox: { type: "array", items: { type: "number" } }, observed: ANY, baseline: ANY, exclusions_passed: ARR, source: STR,
    }, ["id", "rule", "rule_version", "kind", "start", "start_basis", "end", "end_basis", "label", "bbox", "observed", "baseline", "exclusions_passed", "source"]) },
    rules: ANY, rejected_rules: ARR, basis: STR, generated_at: STR,
  }, ["kind", "from", "to", "events", "rules", "rejected_rules", "basis", "generated_at"]),
  // routes.ts's GET /api/v1/graph branches on ?entity=: omitted returns
  // {counts, caveat, note}; given, returns {entity, hops, caveat,
  // ...neighborhood()} i.e. {nodes, edges}. `counts`/GraphNode/GraphEdge
  // shapes read directly from entityGraph.ts's own exported interfaces
  // (EverythingGraph.counts, GraphNode, GraphEdge) — only `caveat` is
  // common to both branches, so it's the only required field.
  voltrade_get_graph: dataObj({
    counts: dataObj({
      nodes: INT, edges: INT, company: INT, person: INT, facility: INT, vessel: INT, institution: INT,
      insider_of: INT, operates: INT, calls_at: INT, owns: INT,
    }, ["nodes", "edges", "company", "person", "facility", "vessel", "institution", "insider_of", "operates", "calls_at", "owns"]),
    caveat: STR, note: STR, entity: STR, hops: INT,
    nodes: { type: "array", items: dataObj({ id: STR, type: STR, label: STR, attrs: ANY }, ["id", "type", "label", "attrs"]) },
    edges: { type: "array", items: dataObj({
      type: STR, from: STR, to: STR, source: STR, confidence: STR, first_seen: ANY, last_seen: ANY, attrs: ANY,
    }, ["type", "from", "to", "source", "confidence", "first_seen", "last_seen", "attrs"]) },
  }, ["caveat"]),
  // routes.ts's `res.json(v1Envelope("stats/secftd", hit.summary, hit.at))`
  // — `hit.summary` typed by secFtd.ts's own exported FtdSummary interface,
  // no optional fields there.
  voltrade_secftd_stats: dataObj({
    period: STR, settlement_dates: INT, newest_date: STR, rows: INT,
    top_fails: { type: "array", items: dataObj({ symbol: STR, name: STR, qty: INT, price: ANY }, ["symbol", "name", "qty", "price"]) },
    qty_floor: INT, top_cap: INT,
  }, ["period", "settlement_dates", "newest_date", "rows", "top_fails", "qty_floor", "top_cap"]),
  // routes.ts's `res.json(v1Envelope("stats/midas", hit.summary, hit.at))`
  // — `hit.summary` typed by secMidas.ts's own exported MidasSummary
  // interface, no optional fields there.
  voltrade_midas_stats: dataObj({
    period: STR, kind_counts: dataObj({ stock: INT, etf: INT }, ["stock", "etf"]),
    newest_date: STR, rows: INT,
    smallcap_watch: { type: "array", items: dataObj({
      ticker: STR, mcapRank: INT, cancelToTrade: ANY, hiddenRatePct: ANY, oddLotRatePct: ANY,
    }, ["ticker", "mcapRank", "cancelToTrade", "hiddenRatePct", "oddLotRatePct"]) },
    smallcap_max_rank: INT, min_trades_for_hidden: INT, top_cap: INT,
  }, ["period", "kind_counts", "newest_date", "rows", "smallcap_watch", "smallcap_max_rank", "min_trades_for_hidden", "top_cap"]),
  // routes.ts's `v1Envelope("data/flight-restrictions-history", body, body.at)`
  // where `body` is swimCapture.ts's flightRestrictionHistoryAnswer(): `at`,
  // FaaTfrHistory's fields (faaTfrArchive.ts FaaTfrHistory / FaaTfrHistoryDay
  // / FaaTfrHistoryEvent, read 2026-11-23), `limits`, `record`
  // (FaaTfrArchiveView), `source`, `note`. Nullable fields (run, skipped,
  // prev_read, first_seen, published_*, outline, the four list fields) are
  // left ANY. server/apiProduct.test.ts checks these keys against a real
  // answer built from a record on disk.
  voltrade_flight_restrictions_history: dataObj({
    at: INT, days_requested: INT, from_day: STR, to_day: STR,
    days: { type: "array", items: dataObj({
      day: STR, recorded: BOOL, run: ANY, listed: INT, left: INT, already_listed: INT, unreadable_lines: INT, skipped: ANY,
    }, ["day", "recorded", "run", "listed", "left", "already_listed", "unreadable_lines", "skipped"]) },
    events: { type: "array", items: dataObj({
      kind: { type: "string", enum: ["listed", "left"] }, seen: STR, prev_read: ANY, notice: STR, citation: STR,
      list: dataObj({ type: ANY, facility: ANY, state: ANY, description: ANY }, ["type", "facility", "state", "description"]),
      first_seen: ANY, first_seen_backfill: BOOL, published_start: ANY, published_end: ANY, outline: ANY,
    }, ["kind", "seen", "prev_read", "notice", "citation", "list", "first_seen", "first_seen_backfill", "published_start", "published_end", "outline"]) },
    events_cut: INT,
    limits: dataObj({ max_days: INT, max_events: INT }, ["max_days", "max_events"]),
    record: dataObj({
      status: { type: "string", enum: ["off", "not_yet", "recording", "paused"] },
      started_at: ANY, last_recorded_read: ANY, open: INT, last: ANY, rows_this_process: INT,
    }, ["status", "started_at", "last_recorded_read", "open", "last", "rows_this_process"]),
    source: STR, note: STR,
  }, ["at", "days_requested", "from_day", "to_day", "days", "events", "events_cut", "limits", "record", "source", "note"]),
  // routes.ts's `v1Envelope("signals", p, Date.parse(p.generated_at))` where
  // `p` is signalProducts.ts's exported SignalProductsPayload — every field
  // below read from that interface (SignalProductRow / InValidationRow /
  // LiveReading / GATE_DEFINITIONS) this session; `tradeable` is the literal
  // type `false` there, so it is pinned as an enum here; `live.generated_at`
  // is `string | null`, left ANY.
  voltrade_signals: dataObj({
    generated_at: STR, ladder_compiled: STR,
    products: { type: "array", items: dataObj({
      root_id: STR, product: STR, measures: STR, validated_channel: STR, cadence: STR,
      data_route: STR, v1_path: STR, detail_route: STR, license_key: STR,
      name: STR, category: STR, status: STR, current_gate: INT, last_update_date: STR, source_ref: STR,
      tradeable: { type: "boolean", enum: [false] },
      license: dataObj({
        resell: { type: "string", enum: ["ok", "share-alike", "conditional", "unknown"] }, attribution: STR, note: STR,
      }, ["resell", "attribution", "note"]),
      live: dataObj({
        state: { type: "string", enum: ["live", "warming_up", "unavailable", "unwired"] }, generated_at: ANY, headline: STR,
      }, ["state", "generated_at", "headline"]),
    }, ["root_id", "product", "measures", "validated_channel", "cadence", "data_route", "v1_path", "detail_route", "license_key",
        "name", "category", "status", "current_gate", "last_update_date", "source_ref", "tradeable", "license", "live"]) },
    unwired: { type: "array", items: STR },
    in_validation: { type: "array", items: dataObj({
      id: STR, name: STR, category: STR, status: STR, current_gate: INT, last_update_date: STR, note: STR,
    }, ["id", "name", "category", "status", "current_gate", "last_update_date", "note"]) },
    gate_definitions: { type: "array", items: dataObj({ gate: INT, name: STR, test: STR }, ["gate", "name", "test"]) },
    honesty: STR,
  }, ["generated_at", "ladder_compiled", "products", "unwired", "in_validation", "gate_definitions", "honesty"]),
};

/** OpenAPI 3.0 document for the live /api/v1 surface — the standard-tooling
 *  counterpart to agentToolSpec() (Postman/Insomnia import, client codegen,
 *  Swagger UI), for spinout-readiness (CLAUDE.md STANDING BEHAVIORS,
 *  SPINOUT-READY DATA LAYER). Deliberately built FROM agentToolSpec()'s
 *  `tools` rather than re-parsing apiMeta()'s free-text `params` strings —
 *  each tool's `input_schema` (JSON-Schema, already unit-tested) and
 *  `endpoint` template ("GET /path/{p}?q={q}") are the one place param
 *  names/types/required-ness are already verified against the real route
 *  handlers, so this reuses that structure instead of inventing a second,
 *  possibly-drifting parse of the same information. Response BODIES: a tool
 *  with a RESPONSE_DATA_SCHEMAS entry (above) gets that hand-verified
 *  `data` shape wrapped in the standard v1Envelope shell (api_version/
 *  license/attribution/resell/generated_at/disclaimer/data — routes.ts's
 *  own v1Envelope()); every other tool keeps the untyped-object fallback —
 *  no endpoint's response is ever typed beyond what was actually read this
 *  session, per the "never fabricate" rule the rest of this module follows
 *  for license/gate claims. */
export interface OpenApiParam {
  name: string;
  in: "path" | "query";
  required: boolean;
  schema: Record<string, unknown>;
  description?: string;
}
export interface OpenApiOperation {
  operationId: string;
  summary: string;
  description: string;
  tags: string[];
  parameters: OpenApiParam[];
  security: Array<Record<string, unknown[]>>;
  "x-license-marks": string[];
  responses: Record<string, { description: string; content?: Record<string, unknown> }>;
}
export type OpenApiPaths = Record<string, Record<string, OpenApiOperation>>;

export function openApiSpec(baseUrl = "https://voltradeai.com") {
  const spec = agentToolSpec(baseUrl);
  const paths: OpenApiPaths = {};
  for (const tool of spec.tools) {
    const [method, rest] = tool.endpoint.split(" ");
    const [pathTemplate, queryPart] = rest.split("?");
    const pathParamNames = [...pathTemplate.matchAll(/\{(\w+)\}/g)].map((m) => m[1]);
    const queryParamNames = queryPart
      ? [...queryPart.matchAll(/(\w+)=\{(\w+)\}/g)].map((m) => m[2])
      : [];
    const required: string[] = tool.input_schema.required;
    const properties = tool.input_schema.properties as unknown as
      Record<string, (Record<string, unknown> & { description?: string }) | undefined>;
    const paramFor = (name: string, kind: "path" | "query"): OpenApiParam => ({
      name,
      in: kind,
      required: kind === "path" ? true : required.includes(name),
      schema: properties[name] || { type: "string" },
      description: properties[name]?.description,
    });
    const tag = (tool.returns_provenance[0] || "data").split("/")[0];
    const dataSchema = RESPONSE_DATA_SCHEMAS[tool.name];
    const responseSchema = dataSchema
      ? dataObj({
          api_version: STR, license: STR, attribution: STR,
          resell: { type: "string", enum: ["ok", "share-alike", "conditional"] },
          generated_at: STR, disclaimer: STR, data: dataSchema,
        }, ["api_version", "license", "attribution", "resell", "generated_at", "disclaimer", "data"])
      : { type: "object" };
    paths[pathTemplate] = {
      [method.toLowerCase()]: {
        operationId: tool.name,
        summary: tool.description.split(". ")[0] + ".",
        description: tool.description,
        tags: [tag],
        parameters: [...pathParamNames.map((n) => paramFor(n, "path")), ...queryParamNames.map((n) => paramFor(n, "query"))],
        security: [{ apiKeyAuth: [] }],
        "x-license-marks": tool.returns_provenance,
        responses: {
          "200": {
            description: dataSchema
              ? "Live data — v1Envelope shell with a hand-verified `data` shape; see x-license-marks and the endpoint's own /api/v1/meta preview for a live example."
              : "Live data — exact field shape not pinned here; see x-license-marks and the endpoint's own /api/v1/meta preview for a live example.",
            content: { "application/json": { schema: responseSchema } },
          },
          ...Object.fromEntries(STATUS_CODES.map((s) => [String(s.code), {
            description: s.meaning, content: { "application/json": { schema: { $ref: "#/components/schemas/Error" } } },
          }])),
        },
      },
    };
  }
  return {
    openapi: "3.0.3",
    info: {
      title: "VolTradeAI Data API",
      version: "v1",
      description: `${spec.ground_truth_note} ${spec.disclaimer} ${API_NOTES.limits} ${API_NOTES.browsers}`,
    },
    servers: [{ url: baseUrl }],
    security: [{ apiKeyAuth: [] }],
    components: {
      securitySchemes: {
        apiKeyAuth: { type: "apiKey", in: "header", name: "x-api-key" },
      },
      schemas: {
        Error: dataObj({ error: { type: "string", description: "What went wrong, in a few words." }, docs: STR }, ["error"]),
      },
    },
    paths,
  };
}
