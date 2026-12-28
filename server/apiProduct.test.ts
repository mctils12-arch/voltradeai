// API product foundation — pure-module tests (no express, no db, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  parseApiKeys, makeRateLimiter, keyId, meterUsage, apiMeta, agentToolSpec, openApiSpec,
  LICENSE_MARKS, TIER_LIMITS, RESPONSE_DATA_SCHEMAS, type OpenApiOperation, type OpenApiParam,
} from "./apiProduct";
import { SIGNAL_PRODUCTS } from "./signalProducts";
import { TRACK_MAX_HOURS, trackAnswer } from "./apiTrack";
import { agentToolsAs, openAiDescription, rateLimitHeaders, toolFormat, STATUS_CODES } from "./apiProduct";

const here = path.dirname(fileURLToPath(import.meta.url));

test("keys are env-seeded only, tiered, and trivially short keys are refused", () => {
  const m = parseApiKeys({ API_PRODUCT_KEYS: "supersecretkey123:alice:pro, k2:short:dev, anotherlongkey456:bob:nonsense" } as any);
  assert.equal(m.size, 2, "short key refused");
  assert.deepEqual(m.get("supersecretkey123"), { label: "alice", tier: "pro" });
  assert.equal(m.get("anotherlongkey456")!.tier, "dev", "unknown tier falls back to dev");
  assert.equal(parseApiKeys({} as any).size, 0, "no env -> no keys -> the API is fully closed");
});

test("rate limiter: per-minute window enforces tier limits and recovers", () => {
  const rl = makeRateLimiter();
  const t0 = 1_000_000_000_000;
  for (let i = 0; i < TIER_LIMITS.dev.perMinute; i++) {
    assert.ok(rl.allow("k", "dev", t0 + i * 10).ok);
  }
  const denied = rl.allow("k", "dev", t0 + 59_000);
  assert.equal(denied.ok, false);
  assert.equal(denied.retryAfterSec, 1, "the oldest request leaves the minute one second later");
  assert.ok(rl.allow("k", "dev", t0 + 61_000 + TIER_LIMITS.dev.perMinute * 10).ok, "window slides");
});

test("metering: raw keys NEVER reach the usage archive — only sha256 prefixes", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-api-"));
  const NOW = Date.UTC(2026, 6, 4, 12, 0, 0);
  meterUsage({ key: "supersecretkey123", endpoint: "/api/v1/stats/archive", status: 200, tier: "dev" }, base, NOW);
  const day = fs.readFileSync(path.join(base, "apiusage", "2026-07-04.jsonl"), "utf8");
  assert.ok(!day.includes("supersecretkey123"), "raw key leaked into the archive");
  const rec = JSON.parse(day.trim());
  assert.equal(rec.k, keyId("supersecretkey123"));
  assert.equal(rec.k.length, 12);
  assert.equal(rec.e, "/api/v1/stats/archive");
});

test("license marks: aircraft-derived endpoints carry ODbL share-alike; OWM is absent from the API entirely", () => {
  assert.equal(LICENSE_MARKS["tracks/aircraft"].resell, "share-alike");
  assert.ok(LICENSE_MARKS["tracks/aircraft"].license.includes("ODbL"));
  assert.equal(LICENSE_MARKS["tracks/vessels"].resell, "conditional");
  assert.equal(LICENSE_MARKS["stats/portdwell"].resell, "conditional", "AIS-derived stats inherit conditionality");
  const meta = apiMeta();
  assert.ok(!JSON.stringify(meta).toLowerCase().includes("openweathermap"),
    "OWM tiles are a display product — they may not appear on the data API");
});

test("meta honesty: gated products listed as coming, never as live endpoints; Graph v1 now IS live", () => {
  const meta = apiMeta();
  const paths = meta.endpoints.map((e: any) => e.path).join(" ");
  assert.ok(!paths.includes("tank"), "tank-fill must not be a live endpoint before gate 2");
  assert.ok(paths.includes("/api/v1/graph"), "Everything Graph v1 shipped — its keyed mirror must be a live endpoint");
  assert.ok(paths.includes("/api/v1/stats/plant-operations"), "EPA CAMD keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/stats/secftd"), "SEC FTD keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/stats/midas"), "SEC MIDAS keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/stats/occ-volume"), "OCC options volume keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/earnings-language"), "SEC 8-K earnings-language keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/earnings-language-history"), "SEC 8-K earnings-language accumulated filing-history keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/appstore-rankings"), "App Store rankings keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/appstore-rankings-history"), "App Store rankings accumulated history keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/github-activity"), "GitHub org engineering-momentum keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/github-activity-history"), "GitHub org engineering-momentum accumulated history keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/crop-conditions"), "USDA NASS crop conditions keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/stats/vix-term-structure"), "Cboe VIX term structure keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/stats/nrc-reactor-status"), "NRC reactor status keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/13f-holdings"), "SEC 13F-HR institutional holdings keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/13f-holdings-history"), "SEC 13F-HR accumulated filing-history keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/stats/eu-macro"), "European macro cluster keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/stats/fred-macro"), "FRED macro cluster keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/bank-failures"), "FDIC bank failures keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/clinical-trials"), "ClinicalTrials.gov change-event keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/fda-events"), "FDA binary-event keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/border-waits"), "CBP border-waits keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/fmcsa-oos"), "FMCSA out-of-service keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/rail-traffic"), "STB rail-traffic keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/dts"), "Treasury DTS keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/tff"), "CFTC TFF keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/treasury-auctions"), "Treasury auction-results keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/gnss-integrity-signal"), "GNSS integrity signal keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/signals"), "Signals PRODUCT catalog keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/dtcc-swaps"), "DTCC SBSDR equity swaps keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/fleet-utilization"), "corporate-fleet utilization keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/insider"), "SEC Form 4 insider transactions keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/insider-history"), "SEC Form 4 accumulated filing-history keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/attention"), "Wikimedia pageviews attention proxy keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/attention-history"), "Wikimedia pageviews accumulated history keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/wiki-attention-signal"), "Wikimedia attention SIGNAL keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/cot"), "CFTC Commitments of Traders keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/cot-history"), "CFTC COT accumulated weekly-archive keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/contracts"), "USAspending federal contract awards keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/short-volume"), "FINRA Reg SHO short-volume keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/short-volume-history"), "FINRA Reg SHO short-volume accumulated history keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/short-interest"), "FINRA consolidated short interest keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/ats-summary"), "FINRA ATS venue summaries keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/methane-plumes"), "GEM methane-plume proximity keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/coal-terminals"), "GEM Global Coal Terminals Tracker keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/coal-mine-features"), "GEM Coal Mine Boundaries and Methane Sources keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/iron-ore-mines"), "GEM Global Iron Ore Mines Tracker keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/chemicals"), "GEM Global Chemicals Inventory keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/iron-steel-plants"), "GEM Global Iron and Steel Tracker keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/lng-shipyards"), "GEM Global LNG Carrier Tracker (by shipyard) keyed mirror shipped — must be a live endpoint");
  assert.ok(paths.includes("/api/v1/data/steel-raw-materials"), "GEM Production-Consumption of Met Coal & Iron Ore by Steel Industry keyed mirror shipped — must be a live endpoint");
  assert.ok(meta.coming_gated.length >= 1, "tank-fill remains the one still-gated product");
  assert.ok(!meta.coming_gated.join(" ").includes("Everything Graph"), "graph must not be listed as coming once live");
  assert.ok(meta.disclaimer.includes("safety-of-life"));
});

test("wiring pinned: /api/v1 routes registered behind requireApiKey; meta is the only public one", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  for (const p of ["/api/v1/meta", "/api/v1/tracks/:kind/:id", "/api/v1/stats/portdwell", "/api/v1/stats/shadow", "/api/v1/stats/archive", "/api/v1/replay/window", "/api/v1/graph", "/api/v1/stats/plant-operations", "/api/v1/stats/secftd", "/api/v1/stats/midas", "/api/v1/stats/occ-volume", "/api/v1/data/earnings-language", "/api/v1/data/earnings-language-history", "/api/v1/data/appstore-rankings", "/api/v1/data/appstore-rankings-history", "/api/v1/data/github-activity", "/api/v1/data/github-activity-history", "/api/v1/data/crop-conditions", "/api/v1/stats/vix-term-structure", "/api/v1/stats/nrc-reactor-status", "/api/v1/data/13f-holdings", "/api/v1/data/13f-holdings-history", "/api/v1/stats/eu-macro", "/api/v1/stats/fred-macro", "/api/v1/data/bank-failures", "/api/v1/data/clinical-trials", "/api/v1/data/fda-events", "/api/v1/data/treasury-auctions", "/api/v1/data/dts", "/api/v1/data/rail-traffic", "/api/v1/data/gnss-integrity-signal", "/api/v1/data/dtcc-swaps", "/api/v1/data/fleet-utilization", "/api/v1/data/insider", "/api/v1/data/insider-history", "/api/v1/data/attention", "/api/v1/data/attention-history", "/api/v1/data/wiki-attention-signal", "/api/v1/data/cot", "/api/v1/data/cot-history", "/api/v1/data/contracts", "/api/v1/data/short-volume", "/api/v1/data/short-volume-history", "/api/v1/data/short-interest", "/api/v1/data/ats-summary", "/api/v1/data/methane-plumes", "/api/v1/data/coal-terminals", "/api/v1/data/coal-mine-features", "/api/v1/data/iron-ore-mines", "/api/v1/data/chemicals", "/api/v1/data/iron-steel-plants", "/api/v1/data/lng-shipyards", "/api/v1/data/steel-raw-materials", "/api/v1/data/jodi-oil-stocks"]) {
    assert.ok(routes.includes(`"${p}"`), `route ${p} missing`);
  }
  const v1Block = routes.slice(routes.indexOf("/api/v1 — the DATA PRODUCT"));
  const guarded = (v1Block.match(/requireApiKey\(req, res\)/g) || []).length;
  assert.ok(guarded >= 20, `expected >=20 key-guarded endpoints, found ${guarded}`);
  assert.ok(routes.includes("meterUsage"), "metering must be wired");
});

test("graph license mark: conditional resell, inherits AIS conditionality like the port stats", () => {
  assert.equal(LICENSE_MARKS["graph"].resell, "conditional");
  assert.ok(LICENSE_MARKS["graph"].license.includes("aisstream"));
});

test("plant-operations license mark: public-domain US-gov data resells freely, unlike the AIS-derived stats", () => {
  assert.equal(LICENSE_MARKS["stats/plant-operations"].resell, "ok");
  assert.ok(LICENSE_MARKS["stats/plant-operations"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["stats/plant-operations"].license.includes("EPA"));
});

test("secftd license mark: public-domain US-gov data resells freely; agent tool documents it", () => {
  assert.equal(LICENSE_MARKS["stats/secftd"].resell, "ok");
  assert.ok(LICENSE_MARKS["stats/secftd"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["stats/secftd"].license.includes("SEC"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_secftd_stats");
  assert.ok(tool, "voltrade_secftd_stats tool must exist");
  assert.deepEqual(tool.returns_provenance, ["stats/secftd"]);
});

test("midas license mark: public-domain US-gov data resells freely; agent tool documents it as an unvalidated candidate filter", () => {
  assert.equal(LICENSE_MARKS["stats/midas"].resell, "ok");
  assert.ok(LICENSE_MARKS["stats/midas"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["stats/midas"].license.includes("SEC"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_midas_stats");
  assert.ok(tool, "voltrade_midas_stats tool must exist");
  assert.deepEqual(tool.returns_provenance, ["stats/midas"]);
  assert.ok(tool.description.includes("not a validated trading signal"), "honesty: gate-2 status must travel with the tool description");
});

test("occ-volume license mark: OCC informational-use terms are CONDITIONAL resell, not ok like the government-produced CAMD/FTD/MIDAS stats; agent tool documents the gate-2 kill honestly", () => {
  assert.equal(LICENSE_MARKS["stats/occ-volume"].resell, "conditional",
    "OCC's own terms require permission for raw bulk resale — must not be mismarked resell:ok like the SEC/EPA public-domain streams");
  assert.ok(LICENSE_MARKS["stats/occ-volume"].license.includes("OCC"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_occ_volume_stats");
  assert.ok(tool, "voltrade_occ_volume_stats tool must exist");
  assert.deepEqual(tool.returns_provenance, ["stats/occ-volume"]);
  assert.ok(tool.description.includes("KILLED"), "honesty: gate-2's killed status must travel with the tool description, not just the raw archive framing");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must also travel with the tool description");
});

test("nrc-reactor-status license mark: public-domain US-gov data resells freely like plant-operations/secftd/midas/crop-conditions, not conditional like OCC/Cboe/issuer-authored streams; agent tool documents gate-2 as unattempted", () => {
  assert.equal(LICENSE_MARKS["stats/nrc-reactor-status"].resell, "ok",
    "NRC Power Reactor Status Reports are US federal government work — must not be mismarked conditional like the OCC/Cboe/issuer-authored streams");
  assert.ok(LICENSE_MARKS["stats/nrc-reactor-status"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["stats/nrc-reactor-status"].attribution.includes("NRC"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_nrc_reactor_status");
  assert.ok(tool, "voltrade_nrc_reactor_status tool must exist");
  assert.deepEqual(tool.returns_provenance, ["stats/nrc-reactor-status"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT"), "honesty: gate-2-unattempted status must travel with the tool description");
});

test("earnings-language license mark: issuer-authored exhibit text is CONDITIONAL resell, unlike the government-produced CAMD/FTD/MIDAS stats; agent tool documents the incomplete gate-2 status", () => {
  assert.equal(LICENSE_MARKS["data/earnings-language"].resell, "conditional",
    "the Exhibit 99 press-release text is issuer-authored, not U.S. government work product — must not be marked resell:ok like the CAMD/FTD/MIDAS datasets");
  assert.ok(LICENSE_MARKS["data/earnings-language"].license.includes("issuer-authored"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_earnings_language");
  assert.ok(tool, "voltrade_earnings_language tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/earnings-language"]);
  assert.ok(tool.description.includes("INCOMPLETE"), "honesty: the gate-2 pilot's incomplete status must travel with the tool description");
});

test("appstore-rankings license mark: CONDITIONAL resell like earnings-language, not ok like the government-produced CAMD/FTD/MIDAS stats; agent tool documents gate-2 as not attempted", () => {
  assert.equal(LICENSE_MARKS["data/appstore-rankings"].resell, "conditional",
    "the underlying Apple feeds are public but conditional on low-volume internal use — a metered external mirror must not be mismarked resell:ok");
  assert.ok(LICENSE_MARKS["data/appstore-rankings"].license.includes("Apple"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_appstore_rankings");
  assert.ok(tool, "voltrade_appstore_rankings tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/appstore-rankings"]);
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
});

test("appstore-rankings-history (accumulated App Store archive) shares the appstore-rankings license mark and gate status — not a separate root, and it must not silently drop the gate-2 not-attempted status just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_appstore_rankings_history");
  assert.ok(tool, "voltrade_appstore_rankings_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/appstore-rankings"], "must reuse the data/appstore-rankings license mark, not fork a duplicate one for the same watchlist under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1 status must travel with the tool description");
  assert.ok(tool.description.includes("NOT-ATTEMPTED"), "honesty: gate-2's not-yet-attempted status must travel with this companion endpoint's description too");
  assert.equal(tool.input_schema.properties.days.maximum, 90, "must cap the lookback at the same 90-day bound the RAW /api/data/appstore-rankings/history route enforces");
  assert.ok(tool.input_schema.properties.ticker, "must expose the RAW route's per-app series lookup mode");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/appstore-rankings-history");
  assert.ok(entry, "voltrade_appstore_rankings_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/appstore-rankings/history");
});

test("github-activity license mark: CONDITIONAL resell like earnings-language/appstore-rankings, not ok like the government-produced CAMD/FTD/MIDAS stats; agent tool documents gate-2 as not attempted", () => {
  assert.equal(LICENSE_MARKS["data/github-activity"].resell, "conditional",
    "GitHub REST/Search API's public repo activity is a conditional accepted use, not government work product — must not be mismarked resell:ok");
  assert.ok(LICENSE_MARKS["data/github-activity"].license.includes("GitHub"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_github_activity");
  assert.ok(tool, "voltrade_github_activity tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/github-activity"]);
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
});

test("github-activity-history (accumulated GitHub org archive) shares the github-activity license mark and gate status — not a separate root, and it must not silently drop the gate-2 not-attempted status just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_github_activity_history");
  assert.ok(tool, "voltrade_github_activity_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/github-activity"], "must reuse the data/github-activity license mark, not fork a duplicate one for the same watchlist under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1 status must travel with the tool description");
  assert.ok(tool.description.includes("NOT-ATTEMPTED"), "honesty: gate-2's not-yet-attempted status must travel with this companion endpoint's description too");
  assert.equal(tool.input_schema.properties.weeks.maximum, 90, "must cap the lookback at the same 90-week bound the RAW /api/data/github-activity/history route enforces");
  assert.ok(tool.input_schema.properties.ticker, "must expose the RAW route's per-org series lookup mode");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/github-activity-history");
  assert.ok(entry, "voltrade_github_activity_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/github-activity/history");
});

test("crop-conditions license mark: USDA NASS is public-domain US-gov data like the CAMD/FTD/MIDAS stats, not conditional like earnings-language/appstore-rankings/github-activity; agent tool documents gate-1-pass/gate-2-unattempted status", () => {
  assert.equal(LICENSE_MARKS["data/crop-conditions"].resell, "ok",
    "USDA NASS QuickStats is US federal government work product — must be marked resell:ok like the other government-produced streams");
  assert.ok(LICENSE_MARKS["data/crop-conditions"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/crop-conditions"].license.includes("NASS"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_crop_conditions");
  assert.ok(tool, "voltrade_crop_conditions tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/crop-conditions"]);
  assert.ok(tool.description.includes("GATE 1 (DATA) PASSED"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
});

test("crop-conditions-history (accumulated USDA NASS archive) shares the crop-conditions license mark and gate status — not a separate root, and it must not silently drop the gate-2 not-attempted status just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_crop_conditions_history");
  assert.ok(tool, "voltrade_crop_conditions_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/crop-conditions"], "must reuse the data/crop-conditions license mark, not fork a duplicate one for the same root under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1 status must travel with the tool description");
  assert.ok(tool.description.includes("NOT-ATTEMPTED"), "honesty: gate-2's not-yet-attempted status must travel with this companion endpoint's description too");
  assert.equal(tool.input_schema.properties.weeks.maximum, 104, "must cap the lookback at the same 104-week bound the RAW /api/data/crop-conditions/history route enforces");
  assert.ok(tool.input_schema.properties.commodity, "must expose the RAW route's per-commodity lookup mode");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/crop-conditions-history");
  assert.ok(entry, "voltrade_crop_conditions_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/crop-conditions/history");
});

test("vix-term-structure license mark: Cboe informational-use terms are CONDITIONAL resell, not ok like the government-produced CAMD/FTD/MIDAS/crop-conditions streams; agent tool documents gate-1-pass/gate-2-unattempted status", () => {
  assert.equal(LICENSE_MARKS["stats/vix-term-structure"].resell, "conditional",
    "Cboe's own terms require permission for raw bulk resale — must not be mismarked resell:ok like the SEC/EPA/USDA public-domain streams");
  assert.ok(LICENSE_MARKS["stats/vix-term-structure"].license.includes("Cboe"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_vix_term_structure");
  assert.ok(tool, "voltrade_vix_term_structure tool must exist");
  assert.deepEqual(tool.returns_provenance, ["stats/vix-term-structure"]);
  assert.ok(tool.description.includes("GATE 1 (DATA) PASSED"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
});

test("13f-holdings license mark: manager-submitted filings are CONDITIONAL resell like earnings-language, not ok like the government-produced CAMD/FTD/MIDAS/crop-conditions/NRC stats; agent tool documents the full-holdings response-shape decision and gate-2 as unattempted", () => {
  assert.equal(LICENSE_MARKS["data/13f-holdings"].resell, "conditional",
    "13F-HR filings are submitted by the reporting institutional manager, not authored or computed by the SEC itself — must not be mismarked resell:ok like the CAMD/FTD/MIDAS/crop-conditions/NRC streams");
  assert.ok(LICENSE_MARKS["data/13f-holdings"].license.includes("13F-HR"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t: any) => t.name === "voltrade_thirteenf_holdings");
  assert.ok(tool, "voltrade_thirteenf_holdings tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/13f-holdings"]);
  assert.ok(tool.description.includes("full"), "honesty: the deliberate full-holdings (not top-25-trimmed) response shape must travel with the tool description");
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
});

test("13f-holdings-history (SEC EDGAR 13F-HR accumulated archive) shares the 13f-holdings license mark and gate status — not a separate root, and it must not silently drop the gate-2 NOT-ATTEMPTED status or the full-holdings response-shape decision just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_thirteenf_holdings_history");
  assert.ok(tool, "voltrade_thirteenf_holdings_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/13f-holdings"], "must reuse the data/13f-holdings license mark, not fork a duplicate one for the same filings under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with this companion endpoint's description too");
  assert.ok(tool.description.includes("FULL"), "honesty: the deliberate full-holdings (not top-25-trimmed) response shape must travel with this companion endpoint's description too — it must not silently regress to the RAW route's display trim");
  assert.equal(tool.input_schema.properties.days.maximum, 120, "must cap the lookback at the same 120-day bound the RAW /api/data/filings13f/history route enforces");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/13f-holdings-history");
  assert.ok(entry, "voltrade_thirteenf_holdings_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/filings13f/history");
  // 2026-11-12: the route is paged by whole archive days with an explicit
  // window and cursor (server/filingHistoryPage.ts, the same contract as
  // insider-history and earnings-language-history) — the spec must advertise
  // the window/limit params and the response schema must carry the
  // truncation contract, so a consumer cannot read a two-day page as a
  // 120-day one again (live on 2026-11-11: 500 filings, 11-09..11-10, days=120).
  for (const k of ["from", "to", "limit"]) assert.ok(tool.input_schema.properties[k], `input_schema must advertise ?${k}=`);
  assert.equal(tool.input_schema.properties.limit.maximum, 500, "page cap advertised = the reader's FILINGS13F_HISTORY_MAX_FILINGS");
  assert.match(entry.params, /from=YYYY-MM-DD&to=YYYY-MM-DD/, "apiMeta params string must show the window form");
  assert.match(entry.desc, /truncated/, "honesty: the endpoint description must name the truncation flag");
  assert.match(tool.description, /truncated/, "honesty: the tool description must name the truncation flag");
  const schema = RESPONSE_DATA_SCHEMAS.voltrade_thirteenf_holdings_history as any;
  for (const k of ["window", "covered", "truncated", "next", "count", "focused_cap", "filings"]) assert.ok(schema.properties[k], `response schema must carry ${k}`);
  for (const k of ["window", "covered", "truncated", "focused_cap"]) assert.ok(schema.required.includes(k), `${k} must be REQUIRED`);
  // 2026-11-19: the filed-day window (server/edgar13fFiledHistory.ts). Since
  // the nightly completeness pass, a deadline day's filings sit under the
  // nights they were recovered (production 2026-11-20: 600 of a 640-filing
  // `?days=2` page were filed on 2026-11-16) — the spec must offer the window
  // that reads by filed day and say what `complete` means.
  for (const k of ["filed_from", "filed_to"]) assert.ok(tool.input_schema.properties[k], `input_schema must advertise ?${k}=`);
  assert.match(tool.endpoint, /filed_from=\{filed_from\}&filed_to=\{filed_to\}/);
  assert.match(entry.params, /filed_from=YYYY-MM-DD&filed_to=YYYY-MM-DD/, "apiMeta params string must show the filed-day form");
  for (const text of [entry.desc, tool.description]) {
    assert.match(text, /edgar_index/, "honesty: the description must name EDGAR's index count");
    assert.match(text, /`complete`; null means the day has not been checked/, "honesty: an unchecked day must not read as complete");
    assert.match(text, /returned whole/, "honesty: a deadline day exceeds the page cap, and the description says so");
  }
  for (const k of ["window_by", "filed_days", "complete_days", "omitted", "archive_days_read"]) assert.ok(schema.properties[k], `response schema must carry ${k}`);
  assert.ok(schema.required.includes("window_by"), "every page says which window it used");
});

test("eu-macro license mark: commercial reuse permitted with attribution resells freely like the public-domain CAMD/FTD/MIDAS/crop-conditions/NRC streams, not conditional like OCC/Cboe/issuer-authored data; agent tool documents it as a REGIME INPUT with gate-2 unattempted", () => {
  assert.equal(LICENSE_MARKS["stats/eu-macro"].resell, "ok",
    "all three source licenses (ECB/Eurostat/Bundesbank) were verified commercial-reuse-permitted-with-attribution at build time — must not be mismarked conditional like OCC/Cboe/issuer-authored streams");
  assert.ok(LICENSE_MARKS["stats/eu-macro"].license.includes("ECB"));
  assert.ok(LICENSE_MARKS["stats/eu-macro"].license.includes("Eurostat"));
  assert.ok(LICENSE_MARKS["stats/eu-macro"].license.includes("Bundesbank"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_eu_macro");
  assert.ok(tool, "voltrade_eu_macro tool must exist");
  assert.deepEqual(tool.returns_provenance, ["stats/eu-macro"]);
  assert.ok(tool.description.includes("REGIME INPUT"), "honesty: the regime-input-only framing must travel with the tool description, same as fredMacro");
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
});

test("fred-macro license mark: 28 public Fed/US-gov series resell freely like the eu-macro/CAMD/FTD/MIDAS/crop-conditions/NRC streams; the 3 restricted (VIXCLS/BAMLH0A0HYM2/UMCSENT) series stay excluded, never product-surfaced; agent tool documents it as a REGIME INPUT with gate-2 unattempted", () => {
  assert.equal(LICENSE_MARKS["stats/fred-macro"].resell, "ok",
    "the exposed series are Fed/US-government-produced (buildMacroPayload already strips the 3 restricted series) — must not be mismarked conditional like OCC/Cboe/issuer-authored streams");
  assert.ok(LICENSE_MARKS["stats/fred-macro"].license.includes("FRED"));
  assert.ok(LICENSE_MARKS["stats/fred-macro"].license.includes("restricted"),
    "the license text must itself document that the 3 third-party-copyrighted series are excluded, not silently omitted");
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_fred_macro");
  assert.ok(tool, "voltrade_fred_macro tool must exist");
  assert.deepEqual(tool.returns_provenance, ["stats/fred-macro"]);
  assert.ok(tool.description.includes("REGIME INPUT"), "honesty: the regime-input-only framing must travel with the tool description, same as eu-macro");
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
  assert.ok(tool.description.includes("EXCLUDED"), "honesty: the 3 restricted series' exclusion must travel with the tool description, not just the license mark");
});

test("bank-failures license mark: public-domain US-gov data resells freely like crop-conditions/NRC/eu-macro/fred-macro, not conditional like OCC/Cboe/issuer-authored streams; agent tool documents gate-2 as unattempted and the null-cost honesty rule", () => {
  assert.equal(LICENSE_MARKS["data/bank-failures"].resell, "ok",
    "the FDIC's own failures endpoint is US federal government work — must not be mismarked conditional like the OCC/Cboe/issuer-authored streams");
  assert.ok(LICENSE_MARKS["data/bank-failures"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/bank-failures"].attribution.includes("FDIC"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_bank_failures");
  assert.ok(tool, "voltrade_bank_failures tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/bank-failures"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
  assert.ok(tool.description.includes("null"), "honesty: the never-coerce-cost-to-zero rule must travel with the tool description");
});

test("clinical-trials license mark: NLM public-domain data resells freely; agent tool carries gate-2-locked and identity-only-ticker honesty", () => {
  assert.equal(LICENSE_MARKS["data/clinical-trials"].resell, "ok");
  assert.ok(LICENSE_MARKS["data/clinical-trials"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/clinical-trials"].attribution.includes("ClinicalTrials.gov"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_clinical_trials");
  assert.ok(tool, "voltrade_clinical_trials tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/clinical-trials"]);
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: gate-2 status must travel with the tool description");
  assert.ok(tool.description.includes("identity-only"), "honesty: the ticker join is identity-only, not point-in-time");
  assert.ok(tool.description.includes("self-reported"), "honesty: dates are sponsor self-reported");
});

test("fda-events license mark: public-domain US-gov data resells freely; agent tool carries no-PDUFA and gate-2-untested honesty", () => {
  assert.equal(LICENSE_MARKS["data/fda-events"].resell, "ok");
  assert.ok(LICENSE_MARKS["data/fda-events"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/fda-events"].attribution.includes("openFDA"));
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_fda_events");
  assert.ok(tool, "voltrade_fda_events tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/fda-events"]);
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: gate-2 status must travel with the tool description");
  assert.ok(tool.description.includes("PDUFA"), "honesty: the no-PDUFA-dates limit must travel with the tool description");
  assert.ok(tool.description.includes("unparsed"), "honesty: adcom date parse-confidence must travel");
});

test("treasury-auctions license mark: public-domain Treasury data resells freely; agent tool carries no-tail and gate-2-untested honesty", () => {
  assert.equal(LICENSE_MARKS["data/treasury-auctions"].resell, "ok");
  assert.ok(LICENSE_MARKS["data/treasury-auctions"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/treasury-auctions"].attribution.includes("TreasuryDirect"));
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_treasury_auctions");
  assert.ok(tool, "voltrade_treasury_auctions tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/treasury-auctions"]);
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: gate-2 status must travel with the tool description");
  assert.ok(tool.description.includes("no tail metric"), "honesty: the no-tail limit must travel with the tool description");
  assert.ok(tool.description.includes("DERIVED"), "honesty: dealer_take is derived, not published");
});

test("dts license mark: public-domain Treasury data resells freely; agent tool carries gate-2-untested and not-a-signal honesty", () => {
  assert.equal(LICENSE_MARKS["data/dts"].resell, "ok");
  assert.ok(LICENSE_MARKS["data/dts"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/dts"].attribution.includes("Daily Treasury Statement"));
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_dts");
  assert.ok(tool, "voltrade_dts tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/dts"]);
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: untested must travel");
  assert.ok(tool.description.includes("NOT a trading signal"), "honesty: raw-not-signal must travel");
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('"/api/v1/data/dts"'), "dts keyed route must be registered");
});

test("fmcsa-oos license mark: public-domain FMCSA data resells freely; agent tool carries gate-2-untested and not-a-signal honesty", () => {
  assert.equal(LICENSE_MARKS["data/fmcsa-oos"].resell, "ok");
  assert.ok(LICENSE_MARKS["data/fmcsa-oos"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/fmcsa-oos"].attribution.includes("Out-of-Service"));
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_fmcsa_oos");
  assert.ok(tool, "voltrade_fmcsa_oos tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/fmcsa-oos"]);
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: untested must travel");
  assert.ok(tool.description.includes("NOT a trading signal"), "honesty: raw-not-signal must travel");
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('"/api/v1/data/fmcsa-oos"'), "fmcsa-oos keyed route must be registered");
});

test("rail-traffic license mark: public-domain STB data resells freely; agent tool carries the gate-2-REJECTED, not-a-signal and interchange-double-count honesty", () => {
  assert.equal(LICENSE_MARKS["data/rail-traffic"].resell, "ok");
  assert.ok(LICENSE_MARKS["data/rail-traffic"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/rail-traffic"].attribution.includes("Surface Transportation Board"));
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_rail_traffic");
  assert.ok(tool, "voltrade_rail_traffic tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/rail-traffic"]);
  assert.ok(tool.description.includes("REJECTED"), "honesty: the gate-2 rejection must travel, not a silent not-attempted");
  assert.ok(tool.description.includes("NOT a trading signal"), "honesty: raw-not-signal must travel");
  assert.ok(tool.description.includes("double-count"), "honesty: per-railroad sums are not a national total");
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('"/api/v1/data/rail-traffic"'), "rail-traffic keyed route must be registered");
});

test("border-waits license mark: public-domain CBP data resells freely; agent tool carries gate-2-untested and not-a-signal honesty", () => {
  assert.equal(LICENSE_MARKS["data/border-waits"].resell, "ok");
  assert.ok(LICENSE_MARKS["data/border-waits"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/border-waits"].attribution.includes("Border Wait Times"));
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_border_waits");
  assert.ok(tool, "voltrade_border_waits tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/border-waits"]);
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: untested must travel");
  assert.ok(tool.description.includes("NOT a trading signal"), "honesty: raw-not-signal must travel");
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('"/api/v1/data/border-waits"'), "border-waits keyed route must be registered");
});

test("tff license mark: public-domain CFTC data resells freely; agent tool carries gate-2-killed and futures-only honesty", () => {
  assert.equal(LICENSE_MARKS["data/tff"].resell, "ok");
  assert.ok(LICENSE_MARKS["data/tff"].license.includes("public domain"));
  assert.ok(LICENSE_MARKS["data/tff"].attribution.includes("Commodity Futures Trading Commission"));
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_tff");
  assert.ok(tool, "voltrade_tff tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/tff"]);
  assert.ok(tool.description.includes("GATE 2 KILLED"), "honesty: the killed verdict must travel with the tool description");
  assert.ok(tool.description.includes("NOT a trading signal"), "honesty: raw-not-signal must travel");
  assert.ok(tool.description.includes("Futures-only"), "honesty: futures-only scope must travel");
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('"/api/v1/data/tff"'), "tff keyed route must be registered");
});

test("gnss-integrity-signal license mark: aircraft-archive-derived ODbL share-alike like tracks/aircraft, not conditional like the AIS-derived stats; agent tool documents it as the first gate-2-passed signal on the API", () => {
  assert.equal(LICENSE_MARKS["data/gnss-integrity-signal"].resell, "share-alike",
    "inherits ODbL from adsb.lol via the aircraft archive, same lineage as tracks/aircraft — must not be mismarked conditional like the AIS-derived stats");
  assert.ok(LICENSE_MARKS["data/gnss-integrity-signal"].license.includes("ODbL"));
  assert.ok(LICENSE_MARKS["data/gnss-integrity-signal"].license.includes("MONETIZATION TRIPWIRE"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_gnss_integrity_signal");
  assert.ok(tool, "voltrade_gnss_integrity_signal tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/gnss-integrity-signal"]);
  assert.ok(tool.description.includes("GATE 2"), "honesty: gate-2-pass status must travel with the tool description");
  assert.ok(tool.description.includes("PARTIAL"), "honesty: gate-1's partial (not full) status must travel with the tool description");
  assert.ok(tool.description.includes("NOT tradeable"), "honesty: this is a statistical signal, not a trading decision — must say so");
});

test("wiki-attention-signal license mark: computed z-score interpretation of CC0 Wikimedia data stays freely resellable like data/attention, not share-alike like the ADS-B-derived gnss signal; agent tool documents it as the second gate-2-passed signal on the API", () => {
  assert.equal(LICENSE_MARKS["data/wiki-attention-signal"].resell, "ok",
    "a computed statistic over our own CC0 Wikimedia archive — must not be mismarked conditional/share-alike like the issuer-authored or ADS-B-derived streams");
  assert.ok(LICENSE_MARKS["data/wiki-attention-signal"].license.includes("CC0"));
  assert.ok(LICENSE_MARKS["data/wiki-attention-signal"].license.includes("GATE 2"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_wiki_attention_signal");
  assert.ok(tool, "voltrade_wiki_attention_signal tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/wiki-attention-signal"]);
  assert.ok(tool.description.includes("GATE 2"), "honesty: gate-2-pass status must travel with the tool description");
  assert.ok(tool.description.includes("does NOT re-check"), "honesty: the live board's own news-free-recheck gap must travel with the tool description");
  assert.ok(tool.description.includes("NOT tradeable"), "honesty: this is a statistical signal, not a trading decision — must say so");
});

test("dtcc-swaps license mark: SEC-mandated dissemination submitted by reporting swap participants, conditional like OCC/Cboe not public-domain like the US-gov streams; agent tool documents gate-1-pass/gate-2-not-attempted honestly", () => {
  assert.equal(LICENSE_MARKS["data/dtcc-swaps"].resell, "conditional",
    "each event is submitted by the reporting swap participant, not authored by DTCC/SEC — must not be mismarked ok like the US-gov streams");
  assert.ok(LICENSE_MARKS["data/dtcc-swaps"].license.includes("Reg SBSR"));
  assert.ok(LICENSE_MARKS["data/dtcc-swaps"].attribution.includes("DTCC"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_dtcc_swaps");
  assert.ok(tool, "voltrade_dtcc_swaps tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/dtcc-swaps"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
});

test("fleet-utilization license mark: aircraft-archive-derived ODbL share-alike like tracks/aircraft/gnss-integrity-signal, not conditional like the AIS-derived stats; agent tool documents gate-1-pass/gate-2-not-attempted honestly", () => {
  assert.equal(LICENSE_MARKS["data/fleet-utilization"].resell, "share-alike",
    "inherits ODbL from adsb.lol via the aircraft archive, same lineage as tracks/aircraft — must not be mismarked conditional like the AIS-derived stats");
  assert.ok(LICENSE_MARKS["data/fleet-utilization"].license.includes("ODbL"));
  assert.ok(LICENSE_MARKS["data/fleet-utilization"].license.includes("MONETIZATION TRIPWIRE"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_fleet_utilization");
  assert.ok(tool, "voltrade_fleet_utilization tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/fleet-utilization"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT been gate-2 tested") || tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
  assert.ok(tool.description.includes("LOWER BOUNDS"), "honesty: the adaptive-sampling lower-bound caveat must travel with the tool description");
});

test("insider (SEC Form 4) license mark: issuer/insider-submitted filings are CONDITIONAL resell like earnings-language/13f-holdings, not ok like the government-produced CAMD/FTD/MIDAS streams; agent tool documents the gate-2 KILL honestly, not a silent gate-2-not-attempted", () => {
  assert.equal(LICENSE_MARKS["data/insider"].resell, "conditional",
    "Form 4 filings are submitted by the reporting insider/issuer, not authored or computed by the SEC itself — must not be mismarked ok like the CAMD/FTD/MIDAS/crop-conditions/NRC streams");
  assert.ok(LICENSE_MARKS["data/insider"].license.includes("Form 4"));
  assert.ok(LICENSE_MARKS["data/insider"].license.includes("KILLED"),
    "honesty: the license mark itself must say the buy-clustering signal hypothesis was gate-2 killed, not just gate-1-passed");
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_insider");
  assert.ok(tool, "voltrade_insider tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/insider"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("KILLED"), "honesty: the gate-2 KILL (not just 'not attempted') must travel with the tool description — this hypothesis was actually tested and failed");
});

test("insider-history (SEC Form 4 accumulated archive) shares the insider license mark and gate status — not a separate root, and it must not silently drop the gate-2 KILL just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_insider_history");
  assert.ok(tool, "voltrade_insider_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/insider"], "must reuse the data/insider license mark, not fork a duplicate one for the same filings under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("KILLED"), "honesty: the gate-2 KILL must travel with this companion endpoint's description too");
  assert.equal(tool.input_schema.properties.days.maximum, 90, "must cap the lookback at the same 90-day bound the RAW /api/data/insider/history route enforces");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/insider-history");
  assert.ok(entry, "voltrade_insider_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/insider/history");
  // 2026-11-12: the route is paged by whole archive days with an explicit
  // window and cursor (server/filingHistoryPage.ts, the same contract as
  // earnings-language-history) — the spec must advertise the window/limit
  // params and the response schema must carry the truncation contract, so a
  // consumer (human or LLM) cannot read a five-day page as a 90-day one again
  // (live on 2026-11-11: 2,000 filings, 11-04..11-10, labelled days=90).
  for (const k of ["from", "to", "limit"]) assert.ok(tool.input_schema.properties[k], `input_schema must advertise ?${k}=`);
  assert.equal(tool.input_schema.properties.limit.maximum, 2000, "page cap advertised = the reader's FORM4_HISTORY_MAX_FILINGS");
  assert.match(entry.params, /from=YYYY-MM-DD&to=YYYY-MM-DD/, "apiMeta params string must show the window form");
  assert.match(entry.desc, /truncated/, "honesty: the endpoint description must name the truncation flag");
  assert.match(tool.description, /truncated/, "honesty: the tool description must name the truncation flag");
  const schema = RESPONSE_DATA_SCHEMAS.voltrade_insider_history as any;
  for (const k of ["window", "covered", "truncated", "next", "count", "filings"]) assert.ok(schema.properties[k], `response schema must carry ${k}`);
  for (const k of ["window", "covered", "truncated"]) assert.ok(schema.required.includes(k), `${k} must be REQUIRED — a page that cannot say what it covered is not a page`);
});

test("earnings-language-history (SEC 8-K accumulated archive) shares the earnings-language license mark and gate status — not a separate root, and it must not silently drop the gate-2 INCOMPLETE status just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_earnings_language_history");
  assert.ok(tool, "voltrade_earnings_language_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/earnings-language"], "must reuse the data/earnings-language license mark, not fork a duplicate one for the same filings under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("INCOMPLETE"), "honesty: the gate-2 pilot's incomplete status must travel with this companion endpoint's description too");
  assert.equal(tool.input_schema.properties.days.maximum, 90, "must cap the lookback at the same 90-day bound the RAW /api/data/earnings-language/history route enforces");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/earnings-language-history");
  assert.ok(entry, "voltrade_earnings_language_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/earnings-language/history");
  // 2026-11-11: the route is paged by whole archive days with an explicit
  // window and cursor — the spec must advertise the window/limit/text params
  // and the response schema must carry the truncation contract, so a
  // consumer (human or LLM) cannot read a 4-day page as a 90-day one again.
  for (const k of ["from", "to", "limit", "text"]) assert.ok(tool.input_schema.properties[k], `input_schema must advertise ?${k}=`);
  assert.equal(tool.input_schema.properties.limit.maximum, 500, "page cap advertised = the reader's EARNINGS8K_HISTORY_MAX_FILINGS");
  assert.match(entry.params, /from=YYYY-MM-DD&to=YYYY-MM-DD/, "apiMeta params string must show the window form");
  assert.match(entry.desc, /truncated/, "honesty: the endpoint description must name the truncation flag");
  const schema = RESPONSE_DATA_SCHEMAS.voltrade_earnings_language_history as any;
  for (const k of ["window", "covered", "truncated", "next", "count", "filings"]) assert.ok(schema.properties[k], `response schema must carry ${k}`);
  for (const k of ["window", "covered", "truncated"]) assert.ok(schema.required.includes(k), `${k} must be REQUIRED — a page that cannot say what it covered is not a page`);
});

test("short-volume-history (FINRA Reg SHO accumulated archive) shares the short-volume license mark and gate status — not a separate root, and it must not silently drop the FAIL/INCONCLUSIVE gate-2 verdict just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_short_volume_history");
  assert.ok(tool, "voltrade_short_volume_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/short-volume"], "must reuse the data/short-volume license mark, not fork a duplicate one for the same data under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("FAIL/INCONCLUSIVE"), "honesty: the two-test FAIL/INCONCLUSIVE verdict must travel with this companion endpoint's description too");
  assert.equal(tool.input_schema.properties.days.maximum, 90, "must cap the lookback at the same 90-day bound the RAW /api/data/short-volume/history route enforces");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/short-volume-history");
  assert.ok(entry, "voltrade_short_volume_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/short-volume/history");
});

test("attention (Wikimedia pageviews) license mark: CC0 public-domain-equivalent resells freely like the government-produced CAMD/FTD/MIDAS streams, not conditional like the issuer-authored insider/13f-holdings/earnings-language streams; agent tool documents gate-2 as not attempted", () => {
  assert.equal(LICENSE_MARKS["data/attention"].resell, "ok",
    "Wikimedia computes pageview counts itself from its own server logs and releases them CC0 — must not be mismarked conditional like the issuer-authored streams");
  assert.ok(LICENSE_MARKS["data/attention"].license.includes("CC0"));
  assert.ok(LICENSE_MARKS["data/attention"].license.includes("Wikimedia"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_attention");
  assert.ok(tool, "voltrade_attention tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/attention"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT been attempted"), "honesty: gate-2's not-yet-attempted status must travel with the tool description");
});

test("attention-history (Wikimedia pageviews accumulated archive) shares the attention license mark and gate status — not a separate root, and it must not silently drop the gate-2 not-attempted status just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_attention_history");
  assert.ok(tool, "voltrade_attention_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/attention"], "must reuse the data/attention license mark, not fork a duplicate one for the same seed under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("NOT-ATTEMPTED") || tool.description.includes("NOT ATTEMPTED"), "honesty: gate-2's not-yet-attempted status must travel with this companion endpoint's description too");
  assert.equal(tool.input_schema.properties.days.maximum, 90, "must cap the lookback at the same 90-day bound the RAW /api/data/attention/history route enforces");
  assert.ok(tool.input_schema.properties.ticker, "must expose the RAW route's per-ticker series lookup mode");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/attention-history");
  assert.ok(entry, "voltrade_attention_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/attention/history");
});

test("CFTC COT license mark: government-published weekly report resells freely like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures/attention streams, not conditional like the issuer-submitted insider/13F/earnings-language/DTCC streams; agent tool documents the gate-2 first-pass screen honestly, not a silent gate-2-not-attempted", () => {
  assert.equal(LICENSE_MARKS["data/cot"].resell, "ok",
    "the CFTC compiles and publishes this report itself as a government work product — must not be mismarked conditional like the issuer-submitted streams");
  assert.ok(LICENSE_MARKS["data/cot"].license.includes("CFTC"));
  assert.ok(LICENSE_MARKS["data/cot"].license.includes("public domain"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_cot");
  assert.ok(tool, "voltrade_cot tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/cot"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("KILLED"), "honesty: the gate-2 first-pass KILL on 6 of 7 markets (not a silent 'not attempted') must travel with the tool description");
  assert.ok(tool.description.includes("Bonferroni"), "honesty: the one nominal survivor's failure to clear multi-comparison correction must travel with the tool description, not read as a validated signal");
});

test("cot-history (CFTC COT accumulated weekly archive) shares the cot license mark and gate status — not a separate root, and it must not silently drop the gate-2 KILL just because it's a windowed companion endpoint", () => {
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_cot_history");
  assert.ok(tool, "voltrade_cot_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/cot"], "must reuse the data/cot license mark, not fork a duplicate one for the same report under a different window");
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("KILLED"), "honesty: the gate-2 KILL must travel with this companion endpoint's description too");
  assert.equal(tool.input_schema.properties.weeks.maximum, 90, "must cap the lookback at the same 90-week bound the RAW /api/data/cot/history route enforces");
  assert.ok(tool.input_schema.properties.code, "must expose the RAW route's per-market code lookup mode");
  assert.ok(tool.input_schema.properties.q, "must expose the RAW route's market search mode");
  const meta = apiMeta();
  const entry = meta.endpoints.find((e) => e.path === "/api/v1/data/cot-history");
  assert.ok(entry, "voltrade_cot_history must have a matching apiMeta().endpoints entry");
  assert.equal(entry.preview, "/api/data/cot/history");
});

test("USAspending contracts license mark: government-published award record resells freely like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures/attention/cot streams, not conditional like the issuer-submitted insider/13F/earnings-language/DTCC streams; agent tool documents the gate-2 REJECTION honestly, not a silent gate-2-not-attempted", () => {
  assert.equal(LICENSE_MARKS["data/contracts"].resell, "ok",
    "the Treasury Department compiles and publishes this award record itself as a government work product — must not be mismarked conditional like the issuer-submitted streams");
  assert.ok(LICENSE_MARKS["data/contracts"].license.includes("USAspending"));
  assert.ok(LICENSE_MARKS["data/contracts"].license.includes("public domain") || LICENSE_MARKS["data/contracts"].license.includes("free incl. commercial"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_usaspending_contracts");
  assert.ok(tool, "voltrade_usaspending_contracts tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/contracts"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("REJECTED"), "honesty: the gate-2 REJECTION (not a silent 'not attempted') must travel with the tool description");
  assert.ok(tool.description.includes("Bonferroni"), "honesty: the one nominally-interesting result's failure to clear multi-comparison correction must travel with the tool description, not read as a validated signal");
});

test("FINRA short-volume license mark: FINRA-published informational-use data is conditional resell like the OCC/Cboe streams, not government work product like the CAMD/FTD/MIDAS/crop-conditions/NRC/eu-macro/fred-macro/bank-failures/attention/cot/contracts streams; agent tool documents the FAIL/INCONCLUSIVE gate-2 verdict honestly, not a silent gate-2-not-attempted or a false KILL", () => {
  assert.equal(LICENSE_MARKS["data/short-volume"].resell, "conditional",
    "FINRA compiles and publishes this file itself under informational-use terms, not as a US government work product — must not be mismarked ok like the government-published streams");
  assert.ok(LICENSE_MARKS["data/short-volume"].license.includes("FINRA"));
  assert.ok(LICENSE_MARKS["data/short-volume"].license.includes("attribution"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_short_volume");
  assert.ok(tool, "voltrade_short_volume tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/short-volume"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1-pass status must travel with the tool description");
  assert.ok(tool.description.includes("FAIL/INCONCLUSIVE"), "honesty: the two-test FAIL/INCONCLUSIVE verdict (not a silent 'not attempted', and not a false 'KILLED') must travel with the tool description");
  assert.ok(tool.description.includes("NOT short interest"), "honesty: short-marked execution volume must not be conflated with short interest in the tool description");
});

test("FINRA consolidated short interest license mark: FINRA-published informational-use data is conditional resell like short-volume/OCC/Cboe, not government work product; agent tool distinguishes settlement POSITIONS from the separate short-volume EXECUTION-flow tool and documents gate-2 as unattempted", () => {
  assert.equal(LICENSE_MARKS["data/short-interest"].resell, "conditional",
    "FINRA compiles and publishes this file itself under informational-use terms, not as a US government work product — must not be mismarked ok like the government-published streams");
  assert.ok(LICENSE_MARKS["data/short-interest"].license.includes("FINRA"));
  assert.ok(LICENSE_MARKS["data/short-interest"].license.includes("attribution"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_short_interest");
  assert.ok(tool, "voltrade_short_interest tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/short-interest"]);
  assert.ok(tool.description.includes("NOT short volume"), "honesty: settlement positions must not be conflated with the separate daily short-volume flow tool");
  assert.ok(tool.description.includes("has NOT been attempted"), "honesty: gate-2-unattempted status must travel with the tool description, not read as a silent pass or kill");
});

test("FINRA ATS venue summaries license mark: FINRA-published informational-use data is conditional resell like short-interest/short-volume/OCC/Cboe, not government work product; agent tool distinguishes venue/execution composition from the separate short-interest/short-volume tools and documents gate-2 as unattempted", () => {
  assert.equal(LICENSE_MARKS["data/ats-summary"].resell, "conditional",
    "FINRA compiles and publishes these files itself under informational-use terms, not as a US government work product — must not be mismarked ok like the government-published streams");
  assert.ok(LICENSE_MARKS["data/ats-summary"].license.includes("FINRA"));
  assert.ok(LICENSE_MARKS["data/ats-summary"].license.includes("attribution"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_ats_summary");
  assert.ok(tool, "voltrade_ats_summary tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/ats-summary"]);
  assert.ok(tool.description.includes("NOT short interest or short volume"), "honesty: venue/execution composition must not be conflated with the separate short-interest/short-volume tools");
  assert.ok(tool.description.includes("has NOT been attempted"), "honesty: gate-2-unattempted status must travel with the tool description, not read as a silent pass or kill");
  assert.ok(tool.description.includes("tiers_covered"), "honesty: partial-tier readings must never be implied complete in the tool description");
});

test("GEM methane-plume proximity license mark: CC BY 4.0 GEM data is freely resellable with attribution like the government-produced streams, not conditional like the issuer-authored/informational-use-terms streams; agent tool documents the actual gate 2(a)/(b)-shipped, 2(c)-FAIL-but-data-limited, 2(d)-unsourced state honestly, never a silent gate-2-pass or a stale unbuilt claim", () => {
  assert.equal(LICENSE_MARKS["data/methane-plumes"].resell, "ok",
    "GEM publishes both source datasets under CC BY 4.0 — must not be mismarked conditional like the issuer-authored or informational-use-terms streams");
  assert.ok(LICENSE_MARKS["data/methane-plumes"].license.includes("CC BY 4.0"));
  assert.ok(LICENSE_MARKS["data/methane-plumes"].license.includes("Global Energy Monitor"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_methane_plumes");
  assert.ok(tool, "voltrade_methane_plumes tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/methane-plumes"]);
  assert.ok(tool.description.includes("GATE 1"), "honesty: gate-1 status must travel with the tool description");
  assert.ok(tool.description.includes("2(a)") && tool.description.includes("2(b)") && tool.description.includes("SHIPPED"), "honesty: gate 2(a)/(b) shipped status must travel with the tool description");
  assert.ok(tool.description.includes("2(c)") && tool.description.toUpperCase().includes("FAIL"), "honesty: the real gate 2(c) FAIL verdict must travel with the tool description, not a stale 'not built' claim");
  assert.ok(tool.description.toUpperCase().includes("DATA-AVAILABILITY-LIMITED"), "honesty: the FAIL's small, single-name-dominated sample must not read as a clean kill");
  assert.ok(tool.description.includes("2(d)") && tool.description.toUpperCase().includes("UNSOURCED"), "honesty: gate 2(d) must be stated as unsourced/not attempted");
  assert.ok(tool.description.includes("not a confirmed or claimed emissions attribution"), "honesty: the proximity join must not read as an emissions claim");
});

test("GEM Global Coal Terminals Tracker license mark: CC BY 4.0 GEM data is freely resellable with attribution like methane-plumes/the government-produced streams, not conditional like the issuer-authored/informational-use-terms streams; agent tool documents the raw_only/no-ladder-gate state honestly", () => {
  assert.equal(LICENSE_MARKS["data/coal-terminals"].resell, "ok",
    "GEM publishes this release under CC BY 4.0 — must not be mismarked conditional like the issuer-authored or informational-use-terms streams");
  assert.ok(LICENSE_MARKS["data/coal-terminals"].license.includes("CC BY 4.0"));
  assert.ok(LICENSE_MARKS["data/coal-terminals"].license.includes("Global Energy Monitor"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_coal_terminals");
  assert.ok(tool, "voltrade_coal_terminals tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/coal-terminals"]);
  assert.ok(tool.description.includes("no predictive claim"), "honesty: RAW catalogued reference data must not read as a trading signal");
  assert.ok(tool.description.includes("raw_only") || tool.description.includes("current_gate 0"), "honesty: the raw_only/no-ladder-gate state must travel with the tool description");
  assert.ok(tool.description.includes("NEVER inferring a role"), "honesty: the terminal-role classifier's drop-not-infer rule must travel with the tool description");
});

test("GEM Coal Mine Boundaries and Methane Sources license mark: CC BY 4.0 GEM data is freely resellable with attribution like coal-terminals/methane-plumes/the government-produced streams, not conditional like the issuer-authored/informational-use-terms streams; agent tool documents the raw_only/no-ladder-gate state honestly", () => {
  assert.equal(LICENSE_MARKS["data/coal-mine-features"].resell, "ok",
    "GEM publishes this release under CC BY 4.0 — must not be mismarked conditional like the issuer-authored or informational-use-terms streams");
  assert.ok(LICENSE_MARKS["data/coal-mine-features"].license.includes("CC BY 4.0"));
  assert.ok(LICENSE_MARKS["data/coal-mine-features"].license.includes("Global Energy Monitor"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_coal_mine_features");
  assert.ok(tool, "voltrade_coal_mine_features tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/coal-mine-features"]);
  assert.ok(tool.description.includes("no predictive claim"), "honesty: RAW catalogued geometry must not read as a trading signal");
  assert.ok(tool.description.includes("raw_only") || tool.description.includes("current_gate 0"), "honesty: the raw_only/no-ladder-gate state must travel with the tool description");
  assert.ok(tool.description.includes("dropped, never guessed"), "honesty: the id/geometry drop-not-guess rule must travel with the tool description");
});

test("GEM Global Iron Ore Mines Tracker license mark: CC BY 4.0 GEM data is freely resellable with attribution like coal-terminals/coal-mine-features/methane-plumes/the government-produced streams, not conditional like the issuer-authored/informational-use-terms streams; agent tool documents the raw_only/no-ladder-gate state honestly", () => {
  assert.equal(LICENSE_MARKS["data/iron-ore-mines"].resell, "ok",
    "GEM publishes this release under CC BY 4.0 — must not be mismarked conditional like the issuer-authored or informational-use-terms streams");
  assert.ok(LICENSE_MARKS["data/iron-ore-mines"].license.includes("CC BY 4.0"));
  assert.ok(LICENSE_MARKS["data/iron-ore-mines"].license.includes("Global Energy Monitor"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_iron_ore_mines");
  assert.ok(tool, "voltrade_iron_ore_mines tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/iron-ore-mines"]);
  assert.ok(tool.description.includes("no predictive claim"), "honesty: RAW catalogued reference data must not read as a trading signal");
  assert.ok(tool.description.includes("raw_only") || tool.description.includes("current_gate 0"), "honesty: the raw_only/no-ladder-gate state must travel with the tool description");
  assert.ok(tool.description.includes("never guessed"), "honesty: the operating-status classifier's degrade-to-unknown rule must travel with the tool description");
});

test("GEM Global Iron and Steel Tracker license mark: CC BY 4.0 GEM data is freely resellable with attribution like coal-terminals/coal-mine-features/iron-ore-mines/chemicals/methane-plumes/the government-produced streams, not conditional like the issuer-authored/informational-use-terms streams; agent tool documents the raw_only/no-ladder-gate state honestly", () => {
  assert.equal(LICENSE_MARKS["data/iron-steel-plants"].resell, "ok",
    "GEM publishes this release under CC BY 4.0 — must not be mismarked conditional like the issuer-authored or informational-use-terms streams");
  assert.ok(LICENSE_MARKS["data/iron-steel-plants"].license.includes("CC BY 4.0"));
  assert.ok(LICENSE_MARKS["data/iron-steel-plants"].license.includes("Global Energy Monitor"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_iron_steel_plants");
  assert.ok(tool, "voltrade_iron_steel_plants tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/iron-steel-plants"]);
  assert.ok(tool.description.includes("no predictive claim"), "honesty: RAW catalogued reference data must not read as a trading signal");
  assert.ok(tool.description.includes("raw_only") || tool.description.includes("current_gate 0"), "honesty: the raw_only/no-ladder-gate state must travel with the tool description");
  assert.ok(tool.description.toLowerCase().includes("never inferring"), "honesty: the production-technology classifier's presence-priority/never-infer rule must travel with the tool description");
});

test("GEM Global LNG Carrier Tracker (by shipyard) license mark: CC BY 4.0 GEM data is freely resellable with attribution like coal-terminals/coal-mine-features/iron-ore-mines/chemicals/iron-steel-plants/methane-plumes/the government-produced streams, not conditional like the issuer-authored/informational-use-terms streams; agent tool documents the raw_only/no-ladder-gate state AND the shipyard-not-vessel-position aggregation honestly", () => {
  assert.equal(LICENSE_MARKS["data/lng-shipyards"].resell, "ok",
    "GEM publishes this release under CC BY 4.0 — must not be mismarked conditional like the issuer-authored or informational-use-terms streams");
  assert.ok(LICENSE_MARKS["data/lng-shipyards"].license.includes("CC BY 4.0"));
  assert.ok(LICENSE_MARKS["data/lng-shipyards"].license.includes("Global Energy Monitor"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_lng_shipyards");
  assert.ok(tool, "voltrade_lng_shipyards tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/lng-shipyards"]);
  assert.ok(tool.description.includes("no predictive claim"), "honesty: RAW catalogued reference data must not read as a trading signal");
  assert.ok(tool.description.includes("raw_only") || tool.description.includes("current_gate 0"), "honesty: the raw_only/no-ladder-gate state must travel with the tool description");
  assert.ok(tool.description.includes("NEVER a per-carrier point layer") || tool.description.toLowerCase().includes("not its current position"), "honesty: the shipyard-not-vessel-position aggregation framing must travel with the tool description, not just live in code comments");
});

test("GEM Production-Consumption of Met Coal & Iron Ore by Steel Industry license mark: CC BY 4.0 GEM data is freely resellable with attribution like coal-terminals/coal-mine-features/iron-ore-mines/chemicals/iron-steel-plants/lng-shipyards/methane-plumes/the government-produced streams, not conditional like the issuer-authored/informational-use-terms streams; agent tool documents the raw_only/no-ladder-gate state AND the country-choropleth (not point-layer) shape honestly", () => {
  assert.equal(LICENSE_MARKS["data/steel-raw-materials"].resell, "ok",
    "GEM publishes this release under CC BY 4.0 — must not be mismarked conditional like the issuer-authored or informational-use-terms streams");
  assert.ok(LICENSE_MARKS["data/steel-raw-materials"].license.includes("CC BY 4.0"));
  assert.ok(LICENSE_MARKS["data/steel-raw-materials"].license.includes("Global Energy Monitor"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_steel_raw_materials");
  assert.ok(tool, "voltrade_steel_raw_materials tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/steel-raw-materials"]);
  assert.ok(tool.description.includes("no predictive claim"), "honesty: RAW catalogued reference data must not read as a trading signal");
  assert.ok(tool.description.includes("raw_only") || tool.description.includes("current_gate 0"), "honesty: the raw_only/no-ladder-gate state must travel with the tool description");
  assert.ok(tool.description.includes("no per-facility coordinates") || tool.description.toLowerCase().includes("choropleth"), "honesty: the country-choropleth (not point-layer) shape must travel with the tool description, not just live in code comments");
});

test("JODI oil closing-stock license mark: free-with-acknowledgment JODI data resells freely with attribution like the government-produced/CC-BY streams, not conditional like the issuer-authored/informational-use-terms streams; agent tool documents the gate-1-pass/gate-2-KILLED state honestly, not a silent gate-2-not-attempted", () => {
  assert.equal(LICENSE_MARKS["data/jodi-oil-stocks"].resell, "ok",
    "JODI data are free with acknowledgment — must not be mismarked conditional like the issuer-authored or informational-use-terms streams");
  assert.ok(LICENSE_MARKS["data/jodi-oil-stocks"].license.includes("JODI"));
  assert.ok(LICENSE_MARKS["data/jodi-oil-stocks"].license.toLowerCase().includes("free with acknowledgment"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_jodi_oil_stocks");
  assert.ok(tool, "voltrade_jodi_oil_stocks tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/jodi-oil-stocks"]);
  assert.ok(tool.description.includes("GATE 1") && tool.description.includes("PASSED"), "honesty: gate-1 pass status must travel with the tool description");
  assert.ok(tool.description.includes("GATE 2") && tool.description.includes("KILLED"), "honesty: the gate-2 kill must travel with the tool description, not a silent gate-2-not-attempted");
  assert.ok(tool.description.includes("no predictive claim"), "honesty: RAW self-reported levels must not read as a trading signal");
});

test("UN Comtrade license mark: 'free with citation, no bulk redistribution' is CONDITIONAL resell like the issuer-authored/informational-use-terms streams, not freely resellable like JODI/CFTC-COT/government-work-product streams; agent tool documents the gate-1-pass/gate-2-not-attempted state honestly", () => {
  assert.equal(LICENSE_MARKS["data/un-comtrade"].resell, "conditional",
    "UN Comtrade's own terms forbid bulk redistribution of the raw database — must not be mismarked freely resellable");
  assert.ok(LICENSE_MARKS["data/un-comtrade"].license.includes("UN Comtrade"));
  assert.ok(LICENSE_MARKS["data/un-comtrade"].license.toLowerCase().includes("bulk redistribution"));
  const spec = agentToolSpec();
  const tool = spec.tools.find((t) => t.name === "voltrade_un_comtrade");
  assert.ok(tool, "voltrade_un_comtrade tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/un-comtrade"]);
  assert.ok(tool.description.includes("GATE 1") && tool.description.includes("PASSED"), "honesty: gate-1 pass status must travel with the tool description");
  assert.ok(tool.description.includes("GATE 2") && tool.description.toLowerCase().includes("not attempted"), "honesty: gate-2-not-attempted must travel with the tool description, not read as a pass");
  assert.ok(tool.description.includes("no predictive claim"), "honesty: RAW self-reported levels must not read as a trading signal");
});

test("flight-restrictions-history license mark: our own record of a public-domain FAA list resells freely; the mark, the catalog and the agent tool each say what the record cannot show", () => {
  const mark = LICENSE_MARKS["data/flight-restrictions-history"];
  assert.equal(mark.resell, "ok");
  assert.ok(mark.license.includes("public domain"));
  assert.ok(mark.license.includes("tfr.faa.gov"));
  // the limits of a 30-minute record travel with every response (the envelope spreads the mark)
  assert.ok(mark.license.includes("every 30 minutes"), "resolution must travel with the licence line");
  assert.ok(mark.license.includes("since 2026-11-22"), "the record's start must travel with the licence line");
  assert.ok(mark.license.includes("Not for flight planning"), "not-operational must travel");
  assert.ok(mark.attribution.includes("Federal Aviation Administration"));
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_flight_restrictions_history");
  assert.ok(tool, "voltrade_flight_restrictions_history tool must exist");
  assert.deepEqual(tool.returns_provenance, ["data/flight-restrictions-history"]);
  assert.equal(tool.endpoint, "GET /api/v1/data/flight-restrictions-history?days={days}");
  assert.ok(tool.description.includes("NOT a trading signal"), "honesty: raw-not-signal must travel");
  assert.ok(tool.description.includes("NOT been gate-2 tested"), "honesty: untested must travel");
  assert.ok(tool.description.includes("which is not the same as no changes"), "an unrecorded day must not read as a quiet day");
  assert.ok(tool.description.includes("Not for flight planning"), "not-operational must travel");
  const days = (tool.input_schema.properties as Record<string, { maximum?: number; default?: number }>).days;
  assert.deepEqual([days.maximum, days.default], [31, 7]);
  const entry = (apiMeta().endpoints as Array<{ path: string; params: string; desc: string; preview?: string }>).find((e) => e.path === "/api/v1/data/flight-restrictions-history");
  assert.ok(entry, "the keyed mirror must be in the live catalog /developers reads");
  assert.equal(entry.preview, "/api/data/swim/notam/tfrs/history");
  assert.ok(entry.params.includes("days<=31"));
  assert.ok(entry.desc.includes("NOT a trading signal") && entry.desc.includes("Not for flight planning"));
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('"/api/v1/data/flight-restrictions-history"'), "the keyed route must be registered");
  // the mirror answers with the public route's own function: one reader, not a second copy
  const block = routes.slice(routes.indexOf('app.get("/api/v1/data/flight-restrictions-history"'));
  const handler = block.slice(0, block.indexOf("\n  });"));
  assert.ok(handler.includes("requireApiKey(req, res)"), "key-guarded");
  assert.ok(handler.includes("flightRestrictionHistoryAnswer(Date.now(), (req.query as Record<string, unknown>).days)"), "same bounded reader as the public route");
  assert.ok(handler.includes('v1Envelope("data/flight-restrictions-history", body, body.at)'), "generated_at is the read's own time");
  assert.equal((handler.match(/meterUsage\(/g) || []).length, 2, "metered on both outcomes");
});

test("every v1 endpoint documents a preview (or states it needs a live id), so /developers can't silently drift", () => {
  const meta = apiMeta();
  for (const e of meta.endpoints as any[]) {
    if (e.path === "/api/v1/tracks/:kind/:id") continue; // needs a real id, no static preview possible
    assert.ok(typeof e.preview === "string" && e.preview.length > 0, `${e.path} missing a preview route for the docs explorer`);
  }
});

test("honesty: every v1 response and its public preview mirror carry generated_at, so freshness is never silently omitted", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(/const v1Envelope = .*generated_at: new Date\(generatedAt/s.test(routes), "v1Envelope must stamp generated_at");
  for (const call of ['v1Envelope("stats/portdwell", dwellCache.data, dwellCache.at)',
                       'v1Envelope("stats/shadow", shadowCache.data, shadowCache.at)']) {
    assert.ok(routes.includes(call), `expected cache-timestamped envelope call: ${call}`);
  }
  for (const previewSnippet of ['res.json({ ...shadowCache.data, generated_at:',
                                 'res.json({ ...dwellCache.data, generated_at:',
                                 'res.json({ ...publicArchiveStats(archiveStats()), generated_at:']) {
    assert.ok(routes.includes(previewSnippet), `public preview route missing generated_at: ${previewSnippet}`);
  }
});

test("agent tool spec: one tool per LIVE endpoint (meta excluded), gated signals never leak in", () => {
  const spec = agentToolSpec();
  // meta is docs-about-docs and is not a tool; every other live endpoint is.
  const liveDataEndpoints = apiMeta().endpoints.filter((e: any) => e.path !== "/api/v1/meta");
  assert.equal(spec.tools.length, liveDataEndpoints.length, "tool count must track the live data endpoints");
  // Gated signals may be NAMED in excluded_gated (honest roadmap) but must
  // never appear as a callable tool — scan the tools array specifically.
  const toolBlob = JSON.stringify(spec.tools).toLowerCase();
  assert.ok(!toolBlob.includes("tank"), "gated tank-fill signal must never appear as a tool");
  assert.ok(!toolBlob.includes("timeline"), "gated entity timelines must never appear as a tool");
  assert.ok(!toolBlob.includes("openweathermap"), "OWM is a display product, not on the data API");
  // The gated roadmap is surfaced honestly as excluded, not silently dropped.
  assert.deepEqual(spec.excluded_gated, apiMeta().coming_gated);
});

test("agent tool spec: every tool is valid JSON-Schema and its provenance keys resolve to real license marks", () => {
  const spec = agentToolSpec();
  for (const tool of spec.tools as any[]) {
    assert.ok(/^voltrade_[a-z_]+$/.test(tool.name), `tool name not agent-safe: ${tool.name}`);
    assert.equal(tool.input_schema.type, "object", `${tool.name} input_schema must be an object`);
    assert.ok(tool.input_schema.properties && typeof tool.input_schema.properties === "object");
    assert.ok(Array.isArray(tool.returns_provenance) && tool.returns_provenance.length > 0,
      `${tool.name} must declare what it returns`);
    for (const mark of tool.returns_provenance) {
      assert.ok(LICENSE_MARKS[mark], `${tool.name} references unknown license mark ${mark}`);
    }
  }
  // Provenance travels WITH the spec so an agent can cite it, not just the number.
  assert.deepEqual(spec.license_marks, LICENSE_MARKS);
  assert.ok(spec.ground_truth_note.toLowerCase().includes("provenance"));
  assert.ok(apiMeta().agent_tools === "/api/v1/agent-tools", "meta must point agents at the tool spec");
});

test("agent tool spec: /api/v1/agent-tools is wired and public (docs, not data — like /meta)", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('"/api/v1/agent-tools"'), "agent-tools route missing");
  assert.ok(routes.includes("agentToolSpec()"), "agent-tools must serve agentToolSpec()");
  // It sits with the public meta doc, NOT behind requireApiKey (it's a spec, not data).
  const specLine = routes.split("\n").find((l) => l.includes('"/api/v1/agent-tools"')) || "";
  assert.ok(!specLine.includes("requireApiKey"), "the spec itself is public documentation");
});

test("openapi spec: one path per LIVE endpoint (meta excluded), gated signals never leak in", () => {
  const doc = openApiSpec();
  const liveDataEndpoints = apiMeta().endpoints.filter((e) => e.path !== "/api/v1/meta");
  assert.equal(Object.keys(doc.paths).length, liveDataEndpoints.length,
    "path count must track the live data endpoints, same as agent-tools");
  const pathsBlob = JSON.stringify(doc.paths).toLowerCase();
  assert.ok(!pathsBlob.includes("tank"), "gated tank-fill signal must never appear as a path");
  assert.ok(!pathsBlob.includes("timeline"), "gated entity timelines must never appear as a path");
  assert.ok(!pathsBlob.includes("openweathermap"), "OWM is a display product, not on the data API");
  assert.equal(apiMeta().openapi_spec, "/api/v1/openapi.json", "meta must point tooling at the OpenAPI doc");
});

test("openapi spec: valid 3.0 shape, apiKey security scheme, and params derived from the SAME input_schema agent-tools already unit-tests (no second, drifting parse)", () => {
  const doc = openApiSpec("https://voltradeai.com");
  assert.equal(doc.openapi, "3.0.3");
  assert.equal(doc.info.title, "VolTradeAI Data API");
  assert.deepEqual(doc.servers, [{ url: "https://voltradeai.com" }]);
  assert.deepEqual(doc.components.securitySchemes.apiKeyAuth, { type: "apiKey", in: "header", name: "x-api-key" });
  assert.deepEqual(doc.security, [{ apiKeyAuth: [] }]);

  // tracks/{kind}/{id}?hours — one required path param with an enum, one
  // required path param with no enum, one optional integer query param —
  // every field pulled from agentToolSpec()'s own input_schema, not re-typed.
  const trackOp = doc.paths["/api/v1/tracks/{kind}/{id}"].get;
  const byName = (op: OpenApiOperation, n: string): OpenApiParam | undefined => op.parameters.find((p) => p.name === n);
  assert.deepEqual(byName(trackOp, "kind"), { name: "kind", in: "path", required: true, schema: { type: "string", enum: ["aircraft", "vessels", "trains"], description: "Asset class." }, description: "Asset class." });
  assert.equal(byName(trackOp, "id")!.required, true);
  const hoursParam = byName(trackOp, "hours")!;
  assert.equal(hoursParam.in, "query");
  assert.equal(hoursParam.required, false, "hours is optional (default 24) per the agent tool's own schema");
  assert.equal(hoursParam.schema.type, "integer");
  assert.equal(hoursParam.schema.maximum, TRACK_MAX_HOURS, "the archive read holds two UTC days at most");
  assert.ok(trackOp.security.length && trackOp.responses["200"] && trackOp.responses["401"], "every op needs security + documented error responses");

  // graph?entity&hops — both optional query params, no path params.
  const graphOp = doc.paths["/api/v1/graph"].get;
  assert.equal(graphOp.parameters.length, 2);
  assert.ok(graphOp.parameters.every((p) => p.in === "query" && p.required === false));

  // a no-param endpoint gets zero parameters, not a fabricated one.
  assert.deepEqual(doc.paths["/api/v1/stats/portdwell"].get.parameters, []);

  // every op's x-license-marks resolves to a real, exported license mark.
  for (const item of Object.values(doc.paths)) {
    for (const marks of [item.get["x-license-marks"]]) {
      for (const m of marks) assert.ok(LICENSE_MARKS[m], `unknown license mark ${m}`);
    }
  }
});

test("openapi spec: RESPONSE_DATA_SCHEMAS keys are all real, live tool names — no stale/typo'd entry", () => {
  const toolNames = new Set(agentToolSpec().tools.map((t) => t.name));
  for (const key of Object.keys(RESPONSE_DATA_SCHEMAS)) {
    assert.ok(toolNames.has(key), `RESPONSE_DATA_SCHEMAS has an entry for "${key}", which is not a live agent-tools name`);
  }
});

test("openapi spec: a tool WITH a hand-verified schema gets the v1Envelope shell wrapping its own data shape, not the generic fallback", () => {
  const doc = openApiSpec();
  const cotOp = doc.paths["/api/v1/data/cot"].get;
  const schema = cotOp.responses["200"].content!["application/json"] as { schema: Record<string, unknown> };
  assert.equal(schema.schema.type, "object");
  const props = schema.schema.properties as Record<string, unknown>;
  // envelope shell fields (routes.ts's own v1Envelope: api_version + LICENSE_MARKS spread + generated_at + disclaimer + data)
  for (const envelopeField of ["api_version", "license", "attribution", "resell", "generated_at", "disclaimer", "data"]) {
    assert.ok(props[envelopeField], `envelope field "${envelopeField}" missing from the wrapped schema`);
  }
  assert.deepEqual((props.data as Record<string, unknown>).properties, RESPONSE_DATA_SCHEMAS.voltrade_cot.properties);
  assert.notEqual(schema.schema, undefined);
  assert.ok((schema.schema.required as string[]).includes("data"), "envelope's own data field must be required");
});

test("openapi spec: full coverage — every one of the 42 live tools now has a hand-verified RESPONSE_DATA_SCHEMAS entry, no stale extras", () => {
  const toolNames = agentToolSpec().tools.map((t) => t.name);
  for (const name of toolNames) {
    assert.ok(RESPONSE_DATA_SCHEMAS[name], `"${name}" has no RESPONSE_DATA_SCHEMAS entry`);
  }
  assert.equal(Object.keys(RESPONSE_DATA_SCHEMAS).length, toolNames.length,
    "RESPONSE_DATA_SCHEMAS must have exactly one entry per live tool");
});

test("openapi spec: the generic-object fallback path still exists in source for any FUTURE tool without a schema entry (unexercised today at 100% coverage, but must not silently disappear)", () => {
  const src = fs.readFileSync(path.join(here, "apiProduct.ts"), "utf8");
  assert.ok(src.includes("const dataSchema = RESPONSE_DATA_SCHEMAS[tool.name];"), "response builder must still look up by tool.name");
  assert.ok(src.includes(': { type: "object" };'), "the untyped-object fallback must still exist for a future tool without a hand-verified schema");
});

test("openapi spec: get_track schema matches recentTrackCached()'s own declared return type (datacoreArchive.ts), not a guess", () => {
  const data = RESPONSE_DATA_SCHEMAS.voltrade_get_track as { properties: Record<string, any>; required: string[] };
  assert.deepEqual(data.required, ["id", "kind", "hours", "window", "count", "max_points", "truncated", "points"]);
  const answer = trackAnswer({ id: "a1b2c3", kind: "aircraft", read: [], hours: 24, nowMs: 1_796_010_000_000 });
  for (const k of data.required) assert.ok(k in answer, `trackAnswer() must send ${k}`);
  for (const k of ["t", "la", "lo", "al"]) assert.ok(data.properties.points.items.properties[k].description, `${k} says what it is and its unit`);
  const pointItem = data.properties.points.items;
  assert.deepEqual(pointItem.required, ["t", "la", "lo"]);
  assert.ok("al" in pointItem.properties, "al is present (optional) on the source type");
  const src = fs.readFileSync(path.join(here, "datacoreArchive.ts"), "utf8");
  assert.ok(src.includes("Array<{ t: number; la: number; lo: number; al?: number }>"),
    "recentTrackCached's declared return type changed — re-verify the schema against it");
});

test("openapi spec: archive_stats schema matches archiveStats()'s own object construction (datacoreArchive.ts), including the additionalProperties dict shape for `kinds`", () => {
  const data = RESPONSE_DATA_SCHEMAS.voltrade_archive_stats as any;
  assert.deepEqual(data.required, ["kinds", "totalBytes"], "the folder path is left out of the answer (v1Answers.ts publicArchiveStats)");
  assert.equal(data.properties.base, undefined);
  assert.equal(data.properties.kinds.type, "object");
  assert.deepEqual(data.properties.kinds.additionalProperties.required, ["files", "bytes"]);
});

test("openapi spec: get_graph schema's counts/node/edge fields match entityGraph.ts's own EverythingGraph/GraphNode/GraphEdge interfaces", () => {
  const data = RESPONSE_DATA_SCHEMAS.voltrade_get_graph as any;
  assert.deepEqual(data.required, ["caveat"], "only caveat is common to both the counts-only and entity-neighborhood branches");
  const countsReq = data.properties.counts.required;
  for (const f of ["nodes", "edges", "company", "person", "facility", "vessel", "institution", "insider_of", "operates", "calls_at", "owns"]) {
    assert.ok(countsReq.includes(f), `EverythingGraph.counts field "${f}" missing`);
  }
  const src = fs.readFileSync(path.join(here, "entityGraph.ts"), "utf8");
  for (const f of ["id", "type", "label", "attrs"]) assert.ok(new RegExp(`\\b${f}[?:]`).test(src), `GraphNode field "${f}" not found in entityGraph.ts`);
  for (const f of ["from", "to", "source", "confidence", "first_seen", "last_seen"]) assert.ok(new RegExp(`\\b${f}[?:]`).test(src), `GraphEdge field "${f}" not found in entityGraph.ts`);
});

test("openapi spec: secftd_stats schema matches secFtd.ts's own exported FtdSummary interface field-for-field", () => {
  const data = RESPONSE_DATA_SCHEMAS.voltrade_secftd_stats as any;
  assert.deepEqual(data.required, ["period", "settlement_dates", "newest_date", "rows", "top_fails", "qty_floor", "top_cap"]);
  const src = fs.readFileSync(path.join(here, "secFtd.ts"), "utf8");
  for (const f of data.required) assert.ok(new RegExp(`\\b${f}[?:]`).test(src), `FtdSummary field "${f}" not found in secFtd.ts`);
});

test("openapi spec: midas_stats schema matches secMidas.ts's own exported MidasSummary interface field-for-field", () => {
  const data = RESPONSE_DATA_SCHEMAS.voltrade_midas_stats as any;
  assert.deepEqual(data.required, ["period", "kind_counts", "newest_date", "rows", "smallcap_watch", "smallcap_max_rank", "min_trades_for_hidden", "top_cap"]);
  const src = fs.readFileSync(path.join(here, "secMidas.ts"), "utf8");
  for (const f of data.required) assert.ok(new RegExp(`\\b${f}[?:]`).test(src), `MidasSummary field "${f}" not found in secMidas.ts`);
});

test("openapi spec: the GNSS integrity signal schema's nested field names match the real GnssIntegritySignalSummary interface (gnssIntegritySignal.ts), not a guess", () => {
  const data = RESPONSE_DATA_SCHEMAS.voltrade_gnss_integrity_signal as { properties: Record<string, any>; required: string[] };
  for (const f of ["kind", "root_id", "generated_at", "gate", "verdict", "bands", "region", "methodology_note", "caveats", "license"]) {
    assert.ok(f in data.properties, `GnssIntegritySignalSummary field "${f}" missing`);
    assert.ok(data.required.includes(f), `GnssIntegritySignalSummary field "${f}" should be required — it's non-optional on the source interface`);
  }
  const bandItem = data.properties.bands.items.properties;
  for (const f of ["band", "candidate_k", "candidate_n", "control_rate", "expected_under_null", "p_value", "elevated", "expected_to_elevate"]) {
    assert.ok(f in bandItem, `BandVerdict field "${f}" missing from the bands[] item schema`);
  }
});

test("openapi spec: the wiki-attention-signal schema's nested field names match the real WikiAttentionSignalSummary interface (wikiAttentionSignal.ts), not a guess", () => {
  const data = RESPONSE_DATA_SCHEMAS.voltrade_wiki_attention_signal as { properties: Record<string, any>; required: string[] };
  for (const f of ["kind", "root_id", "generated_at", "gate", "z_threshold", "trailing_window_days",
      "min_baseline_days", "tickers", "spike_count", "validated_effect", "methodology_note", "caveats", "license"]) {
    assert.ok(f in data.properties, `WikiAttentionSignalSummary field "${f}" missing`);
    assert.ok(data.required.includes(f), `WikiAttentionSignalSummary field "${f}" should be required — it's non-optional on the source interface`);
  }
  const tickerItem = data.properties.tickers.items.properties;
  for (const f of ["ticker", "article", "cap_tier", "latest_date", "current_views", "baseline_mean",
      "baseline_days", "baseline_complete", "z_score", "spike"]) {
    assert.ok(f in tickerItem, `TickerZRow field "${f}" missing from the tickers[] item schema`);
  }
  const effect = data.properties.validated_effect.properties;
  for (const f of ["study_date", "bonferroni_alpha", "small_mid", "mega"]) {
    assert.ok(f in effect, `validated_effect field "${f}" missing`);
  }
  const effectRow = effect.small_mid.items.properties;
  for (const f of ["horizon_days", "mean_ratio", "baseline_ratio", "p_value"]) {
    assert.ok(f in effectRow, `ValidatedEffectRow field "${f}" missing from the validated_effect.small_mid[] item schema`);
  }
});

test("openapi spec: every RESPONSE_DATA_SCHEMAS entry is a well-formed JSON-Schema object type with an array `required`", () => {
  for (const [name, schema] of Object.entries(RESPONSE_DATA_SCHEMAS)) {
    assert.equal((schema as any).type, "object", `${name}'s data schema must be type object`);
    assert.ok(Array.isArray((schema as any).required), `${name}'s data schema must declare a required[] (possibly empty)`);
    assert.ok(typeof (schema as any).properties === "object", `${name}'s data schema must declare properties`);
  }
});

test("openapi spec: /api/v1/openapi.json is wired and public (docs, not data — like /meta and /agent-tools)", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('"/api/v1/openapi.json"'), "openapi.json route missing");
  assert.ok(routes.includes("openApiSpec()"), "openapi.json must serve openApiSpec()");
  const specLine = routes.split("\n").find((l) => l.includes('"/api/v1/openapi.json"')) || "";
  assert.ok(!specLine.includes("requireApiKey"), "the spec itself is public documentation");
});

test("signals catalog (/api/v1/signals): endpoint row, agent tool, response schema, license mark and route agree — one payload with the public preview, strictest-posture mark, tradeable pinned false", () => {
  const row = apiMeta().endpoints.find((e) => e.path === "/api/v1/signals");
  assert.ok(row, "endpoint row missing");
  assert.equal(row.preview, "/api/data/signal-products", "the keyed catalog previews as the public signal-products route");
  assert.match(row.desc, /NOT tradeable/);
  assert.match(row.desc, /gate 2/);
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_signals") as any;
  assert.ok(tool, "agent tool missing");
  assert.equal(tool.endpoint, "GET /api/v1/signals");
  assert.deepEqual(tool.returns_provenance, ["signals"]);
  assert.deepEqual(tool.input_schema, { type: "object", properties: {}, required: [] });
  const schema = RESPONSE_DATA_SCHEMAS.voltrade_signals as any;
  assert.ok(schema, "response schema missing");
  for (const k of ["generated_at", "ladder_compiled", "products", "unwired", "in_validation", "gate_definitions", "honesty"]) {
    assert.ok((schema.required as string[]).includes(k), `${k} must be required`);
  }
  const product = schema.properties.products.items;
  assert.deepEqual(product.properties.tradeable, { type: "boolean", enum: [false] }, "no catalog row may ever claim tradeable");
  assert.ok((product.required as string[]).includes("live") && (product.required as string[]).includes("license"));
  assert.deepEqual(product.properties.live.properties.state.enum, ["live", "warming_up", "unavailable", "unwired"]);
  // the catalog-level mark is the STRICTEST posture among the wired rows, and that claim is true today
  const mark = LICENSE_MARKS["signals"];
  assert.equal(mark.resell, "share-alike");
  assert.ok(SIGNAL_PRODUCTS.some((p) => LICENSE_MARKS[p.license_key]?.resell === "share-alike"),
    "a share-alike catalog mark needs at least one share-alike row; loosen the mark only when no row is share-alike");
  for (const p of SIGNAL_PRODUCTS) assert.ok(LICENSE_MARKS[p.license_key], `${p.root_id} license key must resolve`);
  // the openapi document carries it under its own tag with the envelope shell
  const op = (openApiSpec().paths["/api/v1/signals"] as any)?.get;
  assert.ok(op, "openapi path missing");
  assert.equal(op.operationId, "voltrade_signals");
  assert.deepEqual(op.tags, ["signals"]);
  assert.deepEqual(op["x-license-marks"], ["signals"]);
  assert.deepEqual(op.responses["200"].content["application/json"].schema.properties.data, schema);
  // the route: keyed, metered, same builder as the public preview, envelope stamped from the payload's own generated_at
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('app.get("/api/v1/signals", (req, res) => {'));
  assert.ok(routes.includes('v1Envelope("signals", payload, Date.parse(payload.generated_at))'));
  assert.equal((routes.match(/signalProductsPayload\(\)/g) || []).length, 2, "the preview and the keyed route share one payload builder");
  assert.ok(routes.includes('meterUsage({ key: auth.key, endpoint: "/api/v1/signals", status: 200, tier: auth.tier })'));
  assert.ok(routes.includes('meterUsage({ key: auth.key, endpoint: "/api/v1/signals", status: 500, tier: auth.tier })'));
});

test("replay/window (World Replay step 1): keyed manifest documented as archive metadata, its schema keys match a real built manifest", async () => {
  assert.equal(LICENSE_MARKS["replay/window"].resell, "ok");
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_replay_window");
  assert.ok(tool, "voltrade_replay_window tool must exist");
  assert.deepEqual(tool.returns_provenance, ["replay/window"]);
  assert.deepEqual(tool.input_schema.required, ["layers", "bbox"]);
  assert.ok(tool.description.includes("not that anything passed through the view"), "file-level coverage honesty must travel");
  const entry = (apiMeta().endpoints as Array<{ path: string; preview?: string }>).find((e) => e.path === "/api/v1/replay/window");
  assert.ok(entry && entry.preview?.startsWith("/api/data/replay/window?"), "preview carries the params the route requires");
  const op = openApiSpec().paths["/api/v1/replay/window"].get;
  assert.deepEqual(op.parameters.map((p) => [p.name, p.required]), [["layers", true], ["bbox", true], ["from", false], ["to", false], ["zoom", false], ["step", false]]);
  // the schema's keys are the keys a real manifest carries
  const { buildReplayManifest } = await import("./replayWindow");
  const m = await buildReplayManifest({
    fromSec: 1_796_000_000, toSec: 1_796_003_600, defaulted: false,
    bbox: { minLon: -180, minLat: -90, maxLon: 180, maxLat: 90 }, zoom: 5, stepSec: null, layers: ["aircraft"],
  }, { baseDir: fs.mkdtempSync(path.join(os.tmpdir(), "rw-schema-")), nowMs: 1_796_010_000_000, coldSource: null, cacheMs: 0 });
  type Obj = { properties: Record<string, { items?: Obj }>; required: string[] };
  const schema = RESPONSE_DATA_SCHEMAS.voltrade_replay_window as unknown as Obj;
  assert.deepEqual(Object.keys(m).sort(), Object.keys(schema.properties).sort());
  const layerSchema = schema.properties.layers.items as Obj;
  for (const k of Object.keys(m.layers[0])) assert.ok(k in layerSchema.properties, `layer field ${k} missing from the schema`);
  for (const k of layerSchema.required) assert.ok(k in m.layers[0], `schema requires ${k}, the manifest lacks it`);
});

test("rate limiter: the wait is the real one, for the window that is full", () => {
  const rl = makeRateLimiter();
  const t0 = 1_000_000_000_000;
  const { perMinute, perDay } = TIER_LIMITS.dev;
  assert.deepEqual(rl.allow("k", "dev", t0), { ok: true, remainingMinute: perMinute - 1, remainingDay: perDay - 1 });
  for (let i = 1; i < perMinute; i++) rl.allow("k", "dev", t0 + 30_000);
  const full = rl.allow("k", "dev", t0 + 40_000);
  assert.deepEqual([full.ok, full.limitedBy, full.retryAfterSec, full.remainingMinute], [false, "minute", 20, 0]);
  assert.equal(rl.allow("k", "dev", t0 + 60_000).ok, true, "and after that wait one request fits");

  const day = makeRateLimiter();
  for (let i = 0; i < perDay; i++) assert.ok(day.allow("d", "dev", t0 + i * 1_100).ok);
  const lastAt = t0 + perDay * 1_100;
  const denied = day.allow("d", "dev", lastAt);
  assert.equal(denied.limitedBy, "day");
  assert.equal(denied.retryAfterSec, Math.ceil((t0 + 86_400_000 - lastAt) / 1000), "rolling 24 hours: when the first request of the day leaves");
});

test("rate limit headers name both windows, and the wait only when refused", () => {
  assert.deepEqual(rateLimitHeaders({ ok: true, remainingMinute: 59, remainingDay: 9_999 }, "dev"), {
    "X-RateLimit-Limit": "60", "X-RateLimit-Remaining": "59", "X-RateLimit-Limit-Day": "10000", "X-RateLimit-Remaining-Day": "9999",
  });
  assert.equal(rateLimitHeaders({ ok: false, remainingMinute: 0, remainingDay: 5, limitedBy: "minute", retryAfterSec: 12 }, "dev")["Retry-After"], "12");
});

test("an address with required values carries an example that has them, and the reference says so for tracks and replay", () => {
  const meta = apiMeta();
  const of = (p: string) => meta.endpoints.find((e) => e.path === p) as { example?: string; params: string } | undefined;
  assert.equal(of("/api/v1/tracks/:kind/:id")?.example, "/api/v1/tracks/aircraft/a1b2c3?hours=24");
  assert.match(of("/api/v1/replay/window")?.example ?? "", /^\/api\/v1\/replay\/window\?layers=[^&]+&bbox=[^&]+$/);
  for (const e of meta.endpoints) {
    if (/required|:/.test(`${e.path} ${/\(required\)/.exec(e.params)?.[0] ?? ""}`)) assert.ok("example" in e, `${e.path} needs an example`);
  }
  assert.match(of("/api/v1/tracks/:kind/:id")!.params, new RegExp(`hours<=${TRACK_MAX_HOURS}\\b`));
});

test("cot-history offers code and q, and says weeks counts for a code's series", () => {
  const params = openApiSpec().paths["/api/v1/data/cot-history"].get.parameters.map((p) => p.name);
  assert.deepEqual(params, ["weeks", "code", "q"]);
  const tool = agentToolSpec().tools.find((t) => t.name === "voltrade_cot_history")!;
  assert.doesNotMatch(JSON.stringify(tool.input_schema), /Ignored when code is set/);
});

test("short-volume history is described by the 90 days it can hold, nowhere as several years", () => {
  const text = JSON.stringify([apiMeta().endpoints, agentToolSpec().tools].flat().filter((x) => JSON.stringify(x).includes("short-volume-history")));
  assert.match(text, /90 newest trading days/);
  assert.doesNotMatch(text, /multi-year/);
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.doesNotMatch(routes, /multi-year ratio series/);
});

test("the agent tools come in Anthropic's shape, and in OpenAI's and MCP's on request", () => {
  assert.equal(toolFormat(undefined), "anthropic");
  assert.equal(toolFormat("OpenAI"), "openai");
  assert.equal(toolFormat("xml"), null);
  const own = agentToolSpec();
  assert.match(own.format, /^Anthropic/);
  assert.ok(own.tools[0].input_schema && own.tools[0].endpoint, "the default shape is unchanged");
  const openai = agentToolsAs("openai"), mcp = agentToolsAs("mcp");
  assert.equal(openai.tools.length, own.tools.length);
  assert.equal(mcp.tools.length, own.tools.length);
  assert.deepEqual(mcp.tools[0], { name: own.tools[0].name, description: own.tools[0].description, inputSchema: own.tools[0].input_schema });
  const first = openai.tools[0] as { type: string; function: { name: string; parameters: unknown } };
  assert.deepEqual([first.type, first.function.name, first.function.parameters], ["function", own.tools[0].name, own.tools[0].input_schema]);
  assert.equal(openai.endpoints[own.tools[0].name], own.tools[0].endpoint);
  for (const t of openai.tools as { function: { description: string } }[]) assert.ok(t.function.description.length <= 1024);
  const long = `${"One sentence. ".repeat(100)}`;
  assert.match(openAiDescription(long), /sentence\. Shortened; read the full notes at \/developers before relying on it\.$/);
  assert.equal(openAiDescription("Short."), "Short.");
});

test("every address documents the same status codes with the error shape", () => {
  assert.deepEqual(STATUS_CODES.map((s) => s.code), [400, 401, 403, 404, 405, 429, 503]);
  for (const s of STATUS_CODES) assert.doesNotMatch(s.meaning, /[—–]/);
  const doc = openApiSpec();
  for (const item of Object.values(doc.paths)) for (const s of STATUS_CODES) assert.ok(item.get.responses[String(s.code)].content);
  assert.deepEqual(doc.components.schemas.Error.required, ["error"]);
  assert.deepEqual(apiMeta().status_codes, STATUS_CODES);
});

test("nullable and optional fields are declared as the routes send them", () => {
  const p = (name: string) => RESPONSE_DATA_SCHEMAS[name].properties as Record<string, { type?: string; nullable?: boolean }>;
  assert.deepEqual(p("voltrade_short_interest").settlement_date, { type: "string", nullable: true });
  for (const t of ["voltrade_appstore_rankings", "voltrade_bank_failures", "voltrade_clinical_trials", "voltrade_fmcsa_oos"]) {
    assert.equal(p(t).from_saved.type, "boolean", t);
    assert.ok(!(RESPONSE_DATA_SCHEMAS[t].required as string[]).includes("from_saved"));
  }
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  for (const r of ["appstore-rankings", "bank-failures", "clinical-trials", "fmcsa-oos"]) {
    const handler = routes.split(`app.get("/api/v1/data/${r}", `)[1].split("\n  });")[0];
    assert.match(handler, /from_saved: hit\.fromSaved \|\| undefined/, r);
  }
});
