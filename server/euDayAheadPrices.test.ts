// ENTSO-E day-ahead price battery (wishlist 9c's last open follow-up):
// key gate shared with euLoad/euGenerationMix, A44/in+out_Domain param
// contract (no processType), Publication_MarketDocument root (NOT
// GL_MarketDocument), price.amount + currency_Unit.name/
// price_Measure_Unit.name extraction, negative-price handling, forward
// window (now-24h .. now+48h), archive dedup, poll stats.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  euDayAheadPricesEnabled, ZONES, PRICE_ZONES, periodStamp, priceUrl, parseAck, parsePrices,
  fetchPrices, archivePrices, refreshPrices, latestPrices, currentPrices, seedFileInWindow,
  SEED_WINDOW_DAYS, HOURS_BEFORE, HOURS_AFTER,
  oneAuctionOnly, readRecentArchivedPrices, _resetEuDayAheadPricesForTests,
} from "./euDayAheadPrices";

// Mirrors the ENTSO-E Publication_MarketDocument shape (A44 price
// document) per the ENTSO-E API guide + entsoe-py cross-check: distinct
// root element from GL_MarketDocument (load/generation), currency/unit
// carried per TimeSeries, point value tag is price.amount.
const PUB = (series: string) => `<?xml version="1.0"?>
<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:0">
${series}</Publication_MarketDocument>`;
const SERIES = (currency: string | null, unit: string | null, periods: string) => `<TimeSeries>
 <in_Domain.mRID>10YFR-RTE------C</in_Domain.mRID>
 ${currency ? `<currency_Unit.name>${currency}</currency_Unit.name>` : ""}
 ${unit ? `<price_Measure_Unit.name>${unit}</price_Measure_Unit.name>` : ""}
 ${periods}</TimeSeries>`;
const PERIOD = (start: string, res: string, points: [number, string][]) =>
  `<Period><timeInterval><start>${start}</start><end>x</end></timeInterval>
   <resolution>${res}</resolution>
   ${points.map(([p, a]) => `<Point><position>${p}</position><price.amount>${a}</price.amount></Point>`).join("")}
  </Period>`;
const ACK = `<?xml version="1.0"?><Acknowledgement_MarketDocument>
 <Reason><code>999</code><text>Authentication failed.</text></Reason>
</Acknowledgement_MarketDocument>`;

test("key gate: shared with euLoad/euGenerationMix; keyless = zero network calls", async () => {
  assert.equal(euDayAheadPricesEnabled({} as any), false);
  assert.equal(euDayAheadPricesEnabled({ ENTSOE_API_KEY: "x" } as any), true);
  assert.equal(euDayAheadPricesEnabled({ ENTSOE_TOKEN: "x" } as any), true);
  let called = 0;
  const spy = async () => { called++; return { ok: true, status: 200, text: async () => "" }; };
  assert.deepEqual(await fetchPrices(spy as any, {} as any, 0, 0), []);
  assert.equal(called, 0);
});

test("url: A44, in_Domain AND out_Domain both set (no processType), forward window, token encoded", () => {
  const now = Date.parse("2026-07-06T12:00:00Z");
  const u = priceUrl(ZONES.DE_LU, "se cret", now - HOURS_BEFORE * 3600_000, now + HOURS_AFTER * 3600_000);
  assert.ok(u.includes("documentType=A44"));
  assert.ok(!u.includes("processType"), "price document takes no processType, unlike load/generation");
  assert.ok(u.includes("in_Domain=10Y1001A1001A82H") && u.includes("out_Domain=10Y1001A1001A82H"));
  assert.ok(u.includes("periodStart=202607051200") && u.includes("periodEnd=202607081200"),
    "24h before .. 48h after now, not trailing-only like realised load/generation");
  assert.ok(u.includes("securityToken=se%20cret"), "token URL-encoded");
  assert.equal(periodStamp(Date.parse("2026-01-02T03:04:00Z")), "202601020304");
  assert.equal(Object.keys(ZONES).length, 8);
});

test("parseAck: shared acknowledgement shape; Publication docs are not acks", () => {
  assert.equal(parseAck(ACK), "Authentication failed.");
  assert.equal(parseAck(PUB(SERIES("EUR", "MWH", PERIOD("2026-07-06T00:00Z", "PT60M", [[1, "45.20"]])))), null);
});

test("parsePrices: Publication_MarketDocument root required — a GL_MarketDocument (wrong doc type) yields nothing", () => {
  const gl = `<?xml version="1.0"?><GL_MarketDocument>${SERIES("EUR", "MWH",
    PERIOD("2026-07-06T00:00Z", "PT60M", [[1, "45.20"]]))}</GL_MarketDocument>`;
  assert.deepEqual(parsePrices(gl, "FR", "x"), []);
});

test("parsePrices: currency/unit read per-series, price.amount extracted, negative prices preserved (never clamped)", () => {
  const xml = PUB(SERIES("EUR", "MWH",
    PERIOD("2026-07-06T10:00Z", "PT60M", [[1, "45.20"], [2, "-3.50"]])));
  const obs = parsePrices(xml, "FR", "2026-07-07");
  assert.equal(obs.length, 2);
  assert.deepEqual(obs.map((o) => o.price), [45.2, -3.5], "negative day-ahead prices are real (oversupply) and preserved");
  assert.ok(obs.every((o) => o.zone === "FR" && o.currency === "EUR" && o.unit === "MWH" && o.res === "PT60M"));
});

test("parsePrices: missing currency/unit stored as empty string, never guessed as EUR/MWH", () => {
  const obs = parsePrices(PUB(SERIES(null, null, PERIOD("2026-07-06T00:00Z", "PT60M", [[1, "10"]]))), "SE", "x");
  assert.equal(obs.length, 1);
  assert.equal(obs[0].currency, "");
  assert.equal(obs[0].unit, "");
});

test("parsePrices: position math + junk resilience mirrors load/generation parsing", () => {
  const obs = parsePrices(PUB(SERIES("EUR", "MWH",
    PERIOD("2026-07-06T00:00Z", "PT60M", [[1, "50"], [4, "55"]]))), "FR", "2026-07-07");
  assert.equal(obs[0].ts, "2026-07-06T00:00");
  assert.equal(obs[1].ts, "2026-07-06T03:00", "position 4 lands 3h after start — gap stays absent");
  assert.equal(parsePrices(PUB(SERIES("EUR", "MWH", PERIOD("2026-07-06T00:00Z", "PT7M", [[1, "1"]]))), "FR", "x").length, 0);
  assert.equal(parsePrices(PUB(SERIES("EUR", "MWH", PERIOD("2026-07-06T00:00Z", "PT60M", [[1, ""]]))), "FR", "x")[0].price, null,
    "empty price.amount stays null, never zero");
});

test("archive: zone|ts|res|VALUE dedup; day-file keyed by observation day, including FUTURE (tomorrow's published auction)", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "euprices-"));
  const obs = parsePrices(PUB(SERIES("EUR", "MWH",
    PERIOD("2026-07-08T23:00Z", "PT60M", [[1, "60"], [2, "65"]]))), "DE_LU", "2026-07-07");
  assert.equal(archivePrices(obs, base), 2, "tomorrow's already-published auction result archives today");
  assert.equal(archivePrices(obs, base), 0, "exact re-publication never re-archives");
  const revised = parsePrices(PUB(SERIES("EUR", "MWH", PERIOD("2026-07-08T23:00Z", "PT60M", [[1, "58"]]))), "DE_LU", "2026-07-07");
  assert.equal(archivePrices(revised, base), 1, "a corrected republication appends as a new vintage row rather than overwriting");
  const dir = path.join(base, "eudayaheadprices");
  const lines = fs.readFileSync(path.join(dir, "2026-07-08.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
  assert.equal(lines.filter((r) => r.ts === "2026-07-08T23:00").length, 2, "both vintages kept in arrival order");
  assert.ok(seedFileInWindow("2026-07-05.jsonl", Date.parse("2026-07-07")));
  assert.ok(!seedFileInWindow("2020-01-01.jsonl.gz", Date.parse("2026-07-07")),
    `seed window bounded to ${SEED_WINDOW_DAYS}d`);
});

test("gz merge: future/near-term day-files (including not-yet-arrived days) are never gz'd early", async () => {
  const { gzipOldPriceDays } = await import("./euDayAheadPrices");
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "euprices-"));
  const dir = path.join(base, "eudayaheadprices");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "2026-07-08.jsonl"), '{"a":1}\n'); // tomorrow relative to "now" below
  fs.writeFileSync(path.join(dir, "2026-06-01.jsonl"), '{"a":2}\n'); // long past
  assert.equal(gzipOldPriceDays(base, Date.parse("2026-07-07T12:00:00Z")), 1, "only the >=3-day-old file gz's");
  assert.ok(fs.existsSync(path.join(dir, "2026-07-08.jsonl")), "tomorrow's file stays plain, not gz'd");
  assert.ok(fs.existsSync(path.join(dir, "2026-06-01.jsonl.gz")));
});

test("refresh sweep: forward window covers not-yet-published tomorrow honestly, acked zone surfaced in issues, negative-price count", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "euprices-"));
  let calls = 0;
  const fake = async (url: string) => {
    calls++;
    if (url.includes(PRICE_ZONES.SE4)) return { ok: true, status: 200, text: async () => ACK };
    return {
      ok: true, status: 200,
      text: async () => PUB(SERIES("EUR", "MWH",
        PERIOD("2026-07-06T10:00Z", "PT60M", [[1, "40"], [2, "-5"]]))),
    };
  };
  await refreshPrices(fake as any, { ENTSOE_API_KEY: "k" } as any,
                      Date.parse("2026-07-06T12:00:00Z"), base, 0);
  assert.equal(calls, Object.keys(PRICE_ZONES).length);
  const hit = latestPrices();
  assert.ok(hit);
  assert.equal(hit!.stats.length, Object.keys(PRICE_ZONES).length - 1, "acked zone yields no rows — absent from stats, never zero-filled");
  const fr = hit!.stats.find((s) => s.zone === "FR")!;
  assert.equal(fr.latest_price, -5, "position 2 (later timestamp) is latest, even though it is the negative one");
  assert.equal(fr.window_min_price, -5);
  assert.equal(fr.window_max_price, 40);
  assert.equal(fr.window_mean_price, 17.5);
  assert.equal(fr.negative_price_points, 1);
  assert.equal(fr.currency, "EUR");
  assert.equal(fr.unit, "MWH");
  assert.equal(hit!.issues.SE4, "ack: Authentication failed.");
  assert.ok(!("FR" in hit!.issues), "healthy zones carry no issue entry");
});

test("refreshPrices: cold cache backfills from disk when every zone's live fetch fails — same class of fix as euLoad.ts's own cold-cache backfill (a transient ENTSO-E outage must not report warming_up over real archived day-ahead price history)", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "euprices-coldcache-"));
  _resetEuDayAheadPricesForTests();
  try {
    // Real archived history for FR from before the simulated restart.
    const priorObs = [{ zone: "FR", ts: "2026-07-05T10:00", price: 42.5, currency: "EUR", unit: "MWH", res: "PT60M", rt: "2026-07-05" }];
    assert.equal(archivePrices(priorObs as any, base), 1);
    _resetEuDayAheadPricesForTests(); // simulated restart — in-memory dedup/cache gone
    assert.equal(latestPrices(), null, "cache must still be cold going into this cycle");
    const failing = async () => { throw new Error("network unreachable"); };
    await refreshPrices(failing as any, { ENTSOE_API_KEY: "k" } as any,
                        Date.parse("2026-07-06T12:00:00Z"), base, 0);
    const hit = latestPrices();
    assert.ok(hit, "cache must be populated, not left null, despite every zone's live fetch failing");
    assert.equal(hit!.stats.length, 1, "acked/failed zones absent — never zero-filled — but FR's archived history survives");
    assert.equal(hit!.stats[0].zone, "FR");
    assert.equal(hit!.stats[0].latest_price, 42.5);
    const archived = readRecentArchivedPrices(base, Date.parse("2026-07-06T12:00:00Z"), 5);
    assert.equal(archived.length, 1, "readRecentArchivedPrices itself returns the raw archived rows the backfill used");
    assert.equal(archived[0].zone, "FR");
  } finally {
    _resetEuDayAheadPricesForTests();
  }
});

test("refreshPrices: a live poll that returns SOME data must never be shadowed by disk backfill (live always wins over archive)", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "euprices-livewins-"));
  _resetEuDayAheadPricesForTests();
  try {
    const priorObs = [{ zone: "FR", ts: "2026-07-05T10:00", price: 1, currency: "EUR", unit: "MWH", res: "PT60M", rt: "2026-07-05" }];
    archivePrices(priorObs as any, base);
    _resetEuDayAheadPricesForTests();
    const fake = async (url: string) => {
      if (url.includes(ZONES.DE_LU)) {
        return { ok: true, status: 200, text: async () => PUB(SERIES("EUR", "MWH", PERIOD("2026-07-06T10:00Z", "PT60M", [[1, "99"]]))) };
      }
      return { ok: true, status: 200, text: async () => "" };
    };
    await refreshPrices(fake as any, { ENTSOE_API_KEY: "k" } as any,
                        Date.parse("2026-07-06T12:00:00Z"), base, 0);
    const hit = latestPrices();
    assert.ok(hit);
    assert.equal(hit!.stats.length, 1, "only the zone with a real live result — archived FR is not blended in when live has any data");
    assert.equal(hit!.stats[0].zone, "DE_LU");
    assert.equal(hit!.stats[0].latest_price, 99);
  } finally {
    _resetEuDayAheadPricesForTests();
  }
});

test("refreshPrices: an already-warm cache is never overwritten by a transient empty/failed poll", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "euprices-nooverwrite-"));
  _resetEuDayAheadPricesForTests();
  try {
    const fake = async (url: string) => {
      if (url.includes(ZONES.DE_LU)) {
        return { ok: true, status: 200, text: async () => PUB(SERIES("EUR", "MWH", PERIOD("2026-07-06T10:00Z", "PT60M", [[1, "10"]]))) };
      }
      return { ok: true, status: 200, text: async () => "" };
    };
    await refreshPrices(fake as any, { ENTSOE_API_KEY: "k" } as any,
                        Date.parse("2026-07-06T12:00:00Z"), base, 0);
    assert.ok(latestPrices());
    const failing = async () => { throw new Error("network unreachable"); };
    await refreshPrices(failing as any, { ENTSOE_API_KEY: "k" } as any,
                        Date.parse("2026-07-06T13:00:00Z"), base, 0);
    const hit = latestPrices();
    assert.equal(hit!.stats[0].latest_price, 10, "warm cache from the prior cycle survives a later failed poll untouched");
  } finally {
    _resetEuDayAheadPricesForTests();
  }
});

// 2026-12-05: IT and SE answered "No matching data found" (read 2026-12-05):
// their country codes are control areas, not bidding zones, and A44
// prices exist only per bidding zone (ENTSO-E's EIC register, Y_eicCodes.csv).
test("price sweep asks bidding zones only: never Italy's or Sweden's country code; IT's 7 and SE's 4 zones each asked once", async () => {
  const asked: string[] = [];
  const fake = async (url: string) => {
    asked.push(new URL(url).searchParams.get("in_Domain") ?? "");
    return { ok: true, status: 200, text: async () => PUB(SERIES("EUR", "MWH", PERIOD("2026-12-05T10:00Z", "PT60M", [[1, "90"]]))) };
  };
  const rows = await fetchPrices(fake as any, { ENTSOE_API_KEY: "k" } as any, Date.parse("2026-12-05T12:00:00Z"), 0);
  assert.ok(!asked.includes(ZONES.IT), "10YIT-GRTN-----B is a control area: A44 has no data for it");
  assert.ok(!asked.includes(ZONES.SE), "10YSE-1--------K is a market balance area: A44 has no data for it");
  for (const eic of ["10Y1001A1001A73I", "10Y1001A1001A70O", "10Y1001A1001A71M", "10Y1001A1001A788", "10Y1001C--00096J",
    "10Y1001A1001A75E", "10Y1001A1001A74G", "10Y1001A1001A44P", "10Y1001A1001A45N", "10Y1001A1001A46L", "10Y1001A1001A47J"]) {
    assert.equal(asked.filter((a) => a === eic).length, 1, eic);
  }
  for (const z of ["DE_LU", "FR", "ES", "NL", "PL", "BE"]) assert.equal(PRICE_ZONES[z], ZONES[z], `${z} keeps its shared code`);
  assert.equal(asked.length, 17);
  assert.deepEqual(new Set(rows.map((r) => r.zone)), new Set(Object.keys(PRICE_ZONES)), "each zone reported as itself");
  assert.equal(Object.keys(ZONES).length, 8, "load and generation keep the shared country-level map");
});

test("the price in force now is served beside the last published one, and never filled in where it is missing", async () => {
  const o = (zone: string, ts: string, price: number | null, res = "PT60M") => ({ zone, ts, price, currency: "EUR", unit: "MWH", res, rt: "2026-07-06" });
  const now = Date.parse("2026-07-06T11:20:00Z");
  const cur = currentPrices([
    o("FR", "2026-07-06T10:00", 40), o("FR", "2026-07-06T11:00", 45), o("FR", "2026-07-07T21:00", 90),
    o("DE_LU", "2026-07-06T11:00", 30), o("DE_LU", "2026-07-06T11:15", 33, "PT15M"), o("DE_LU", "2026-07-06T11:30", 36, "PT15M"),
    o("ES", "2026-07-06T09:00", 12), o("NL", "2026-07-06T11:00", null),
  ], now);
  assert.deepEqual(cur.get("FR"), { current_ts: "2026-07-06T11:00", current_price: 45, current_resolution: "PT60M" });
  assert.deepEqual(cur.get("DE_LU"), { current_ts: "2026-07-06T11:15", current_price: 33, current_resolution: "PT15M" }, "the finer resolution wins");
  assert.equal(cur.has("ES"), false, "an hour the zone did not publish stays missing");
  assert.equal(cur.has("NL"), false, "a published blank is not a price");

  _resetEuDayAheadPricesForTests();
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "euprices-now-"));
  const fake = async () => ({ ok: true, status: 200, text: async () => PUB(SERIES("EUR", "MWH", PERIOD("2026-07-06T10:00Z", "PT60M", [[1, "40"], [2, "45"], [3, "50"]]))) });
  await refreshPrices(fake as any, { ENTSOE_API_KEY: "k" } as any, now, base, 0);
  const fr = latestPrices(now)!.stats.find((s) => s.zone === "FR")!;
  assert.deepEqual([fr.current_price, fr.latest_price], [45, 50]);
  const later = latestPrices(Date.parse("2026-07-06T14:00:00Z"))!.stats.find((s) => s.zone === "FR")!;
  assert.deepEqual([later.current_price, later.current_ts, later.latest_price], [null, null, 50], "past the published hours there is no current price");
});

test("only the main day-ahead auction is read when an answer holds several for the same hour", () => {
  const T0 = "2026-12-28T00:00Z";
  const s = (price: string, extra: string) => SERIES("EUR", "MWH", PERIOD(T0, "PT60M", [[1, price]])).replace("<TimeSeries>", `<TimeSeries>${extra}`);
  const type = (t: string) => `<contract_MarketAgreement.type>${t}</contract_MarketAgreement.type>`;
  const pos = (n: number) => `<classificationSequence_AttributeInstanceComponent.position>${n}</classificationSequence_AttributeInstanceComponent.position>`;
  // Germany: the main auction is 1, the second exchange 2, whichever comes last
  assert.deepEqual(parsePrices(PUB(s("88.25", type("A01") + pos(1)) + s("136.21", type("A01") + pos(2))), "DE_LU", "x").map((o) => o.price), [88.25]);
  assert.deepEqual(parsePrices(PUB(s("136.21", type("A01") + pos(2)) + s("88.25", type("A01") + pos(1))), "DE_LU", "x").map((o) => o.price), [88.25]);
  // Spain: intraday auctions beside the day-ahead one
  assert.deepEqual(parsePrices(PUB(s("3.30", type("A01")) + s("-0.81", type("A07") + pos(1))), "ES", "x").map((o) => o.price), [3.3]);
  // a zone that marks nothing, and one whose only series carries another number, are read as before
  assert.deepEqual(parsePrices(PUB(s("5", "")), "FR", "x").map((o) => o.price), [5]);
  assert.deepEqual(parsePrices(PUB(s("6", type("A01") + pos(3))), "FR", "x").map((o) => o.price), [6]);
  assert.match(priceUrl("Z", "k", 0, 1), /contract_MarketAgreement\.type=A01/);
});

test("saved prices from before the auctions were told apart are shown only where they agree", () => {
  const o = (zone: string, price: number, auction?: "day-ahead") => ({ zone, ts: "2026-12-28T00:00", price, currency: "EUR", unit: "MWH", res: "PT60M", rt: "x", ...(auction ? { auction } : {}) });
  assert.deepEqual(oneAuctionOnly([o("DE_LU", 88.25), o("DE_LU", 136.21), o("FR", 5)]).map((r) => [r.zone, r.price]), [["FR", 5]]);
  assert.deepEqual(oneAuctionOnly([o("DE_LU", 136.21), o("DE_LU", 88.25, "day-ahead"), o("DE_LU", 88.5, "day-ahead")]).map((r) => r.price), [88.5]);
});
