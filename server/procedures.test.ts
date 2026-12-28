import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { CifpIndex, CifpStore, cycleAt } from "./cifp";
import { DtppStore, PlateCache, parseDtppMetafile } from "./dtpp";
import {
  APPROACH_HONESTY, NOT_FOR_NAVIGATION, NOT_FOR_NAVIGATION_HEADER, findFiledProcedures, parseMetarWind, registerProcedureRoutes, runwayHeadings,
  runwayWinds, suggestApproaches, summarize, type Wind,
  plateUrl, plateCacheControl, cycleBoundedCacheControl, PLATE_IMMUTABLE,
} from "./procedures";

const here = path.dirname(fileURLToPath(import.meta.url));
const CIFP = fs.readFileSync(path.join(here, "__fixtures__", "cifp_kaus_sample.txt"));
const META = fs.readFileSync(path.join(here, "__fixtures__", "dtpp_metafile_sample.xml"), "utf-8");
const idx = CifpIndex.build(CIFP);
const kaus = idx.airport("KAUS")!;
const dtpp = parseDtppMetafile(META);
const nav = (id: string) => idx.navaidName(id);
const summaries = kaus.procedures.map((p) => summarize(kaus, p, dtpp.airports.get("KAUS")!, nav));

// ── filed DP / STAR ─────────────────────────────────────────────────────────
test("filed route text names the DP (+ enroute transition after it) and the STAR (+ transition before it)", () => {
  const m = findFiledProcedures("KAUS.AUS7.JCT J86 ELP..ACT.BLEWE5.KAUS", kaus, kaus);
  assert.deepEqual(m.dp, { id: "AUS7", transition: "JCT", filedAs: null, versionMismatch: false });
  assert.deepEqual(m.star, { id: "BLEWE5", transition: "ACT", filedAs: null, versionMismatch: false });
});

test("filed route: older/newer procedure version is reported as a mismatch, never silently promoted", () => {
  const m = findFiledProcedures("KDFW DCT CWK BLEWE4 KAUS", null, kaus);
  assert.equal(m.dp, null);
  assert.deepEqual(m.star, { id: "BLEWE5", transition: null, filedAs: "BLEWE4", versionMismatch: true });
  assert.deepEqual(findFiledProcedures(null, kaus, kaus), { dp: null, star: null });
  assert.deepEqual(findFiledProcedures("KAUS DCT KDFW", kaus, kaus), { dp: null, star: null });
});

// ── approach suggestions ────────────────────────────────────────────────────
test("runway true headings come from the coded thresholds (18L ~179°, 36R ~359°)", () => {
  const h = new Map(runwayHeadings(kaus).map((r) => [r.runway, r.headingTrue]));
  assert.ok(Math.abs(h.get("18L")! - 178.7) < 1, String(h.get("18L")));
  assert.ok(Math.abs(h.get("36R")! - 358.7) < 1, String(h.get("36R")));
});

test("METAR JSON -> wind; VRB direction is null", () => {
  const w = parseMetarWind([{ icaoId: "KAUS", wdir: 160, wspd: 9, obsTime: 1790747580, rawOb: "METAR KAUS 300553Z 16009KT" }])!;
  assert.deepEqual([w.dirDeg, w.speedKt, w.raw], [160, 9, "METAR KAUS 300553Z 16009KT"]);
  assert.equal(w.obsTime, new Date(1790747580 * 1000).toISOString());
  assert.equal(parseMetarWind([{ wdir: "VRB", wspd: 3 }])!.dirDeg, null);
  assert.equal(parseMetarWind([]), null);
});

test("suggestions: south wind favours RWY 18L; a north wind drops it (tailwind); calm keeps it, labelled", () => {
  const south: Wind = { dirDeg: 160, speedKt: 9, gustKt: null, obsTime: null, raw: null };
  const s = suggestApproaches(kaus, south, summaries);
  assert.equal(s[0].id, "I18L");
  assert.equal(s[0].name, "ILS RWY 18L");
  assert.equal(s[0].charts[0].name, "ILS OR LOC RWY 18L");
  assert.match(s[0].reason, /RWY 18L: 9 kt headwind, 3 kt crosswind/);
  assert.equal(s[0].charts[0].pdf, "00556IL18L.PDF");
  assert.deepEqual(suggestApproaches(kaus, { ...south, dirDeg: 340 }, summaries), []);
  const withLoc = [...summaries, { ...summaries.find((x) => x.id === "I18L")!, id: "L18L", name: "LOC RWY 18L" }];
  assert.ok(!suggestApproaches(kaus, south, withLoc).some((x) => x.id === "L18L"), "LOC is the ILS's fallback, not a second suggestion");
  const calm = suggestApproaches(kaus, { ...south, speedKt: 2 }, summaries);
  assert.match(calm[0].reason, /light\/variable/);
  const none = suggestApproaches(kaus, null, summaries);
  assert.match(none[0].reason, /no current wind/);
  const rw = runwayWinds(kaus, south).find((r) => r.runway === "18L")!;
  assert.ok(rw.headwindKt! > 8 && rw.crosswindKt! < 4);
});

// ── endpoints ───────────────────────────────────────────────────────────────
function synthPdf(): Buffer {
  const content = Buffer.from("BT /F 6 Tf 1 0 0 1 10 10 Tm (NOT A REAL PLATE) Tj ET", "latin1");
  return Buffer.from(`%PDF-1.4\n1 0 obj\n<< /Type /Page /MediaBox [0 0 400 600] /Contents 2 0 R >>\nendobj\n2 0 obj\n<< /Length ${content.length} >>\nstream\n${content.toString("latin1")}\nendstream\nendobj\n%%EOF\n`, "latin1");
}

async function withServer(fn: (base: string, calls: string[]) => Promise<void>) {
  const now = Date.UTC(2026, 8, 30, 12);
  const cycle = cycleAt(now);
  const cifp = new CifpStore({ now: () => now, fetchImpl: (async () => { throw new Error("no network in tests"); }) as typeof fetch });
  cifp._setIndex(idx, cycle);
  const d = new DtppStore({ now: () => now, fetchImpl: (async () => { throw new Error("no network in tests"); }) as typeof fetch });
  d._setIndex(dtpp, cycle);
  const calls: string[] = [];
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "proc-routes-"));
  const plates = new PlateCache({ r2: null, dir, fetchImpl: (async (u: string | URL | Request) => { calls.push(String(u)); return new Response(synthPdf(), { status: 200 }); }) as typeof fetch });
  const app = express();
  registerProcedureRoutes(app, {
    cifp, dtpp: d, plates, now: () => now,
    filedPlan: (cs) => (cs === "SWA1234" ? { departure: "KAUS", arrival: "KAUS", routeText: "KAUS.AUS7.JCT J86 ACT.BLEWE5.KAUS", updatedAt: now } : null),
    metar: async () => ({ dirDeg: 160, speedKt: 9, gustKt: null, obsTime: "2026-09-30T06:00:00.000Z", raw: "METAR KAUS 300553Z 16009KT" }),
  });
  const srv = app.listen(0);
  await new Promise<void>((r) => srv.once("listening", () => r()));
  try {
    await fn(`http://127.0.0.1:${(srv.address() as AddressInfo).port}`, calls);
  } finally {
    srv.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test("GET /api/data/procedures/:airport lists SIDs/STARs/approaches with charts, cycles and honesty", async () => {
  await withServer(async (base) => {
    const r = await fetch(`${base}/api/data/procedures/AUS`);
    assert.equal(r.status, 200);
    const j = await r.json();
    assert.equal(j.airport.icao, "KAUS");
    assert.equal(j.airport.faa, "AUS");
    assert.equal(j.cycle.ident, "2609");
    assert.equal(j.dtppCycle.ident, "2609");
    assert.deepEqual(j.sids.map((p: { id: string }) => p.id), ["AUS7"]);
    assert.equal(j.sids[0].name, "AUSTIN SEVEN");
    assert.equal(j.sids[0].charts.length, 2);
    assert.equal(j.stars[0].charts[0].url, "/api/data/plates/cycle/2609/KAUS/00556BLEWE.PDF", "every handed-out plate URL names its d-TPP cycle");
    assert.equal(j.approaches[0].id, "I18L");
    assert.equal(j.approaches[0].runway, "18L");
    assert.equal(j.charts.airportDiagram.pdf, "00556AD.PDF");
    assert.equal(j.notForNavigation, NOT_FOR_NAVIGATION);
    assert.equal(j.approachHonesty, APPROACH_HONESTY);
    assert.equal((await fetch(`${base}/api/data/procedures/KXYZ`)).status, 404);
    assert.equal((await fetch(`${base}/api/data/procedures/%3Cx%3E`)).status, 400);
  });
});

test("GET …/:procId/path returns GeoJSON legs + fixes with meta", async () => {
  await withServer(async (base) => {
    const j = await (await fetch(`${base}/api/data/procedures/KAUS/I18L/path?transition=HOUKM`)).json();
    assert.equal(j.type, "FeatureCollection");
    assert.equal(j.meta.procedure, "I18L");
    assert.equal(j.meta.selectedTransition, "HOUKM");
    assert.ok(j.features.some((f: { properties: { kind: string } }) => f.properties.kind === "leg"));
    assert.ok(j.features.every((f: { properties: { transition: string | null } }) => f.properties.transition !== "DOFFS"));
    assert.equal(j.source, "FAA CIFP (ARINC 424)");
    assert.equal((await fetch(`${base}/api/data/procedures/KAUS/NOPE1/path`)).status, 404);
  });
});

test("GET /api/data/plates/:airport/:pdf proxies only charts the d-TPP lists, then serves from cache", async () => {
  await withServer(async (base, calls) => {
    const r = await fetch(`${base}/api/data/plates/KAUS/00556IL18L.PDF`);
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("content-type"), "application/pdf");
    assert.equal(r.headers.get("x-plate-cycle"), "2609");
    assert.equal(r.headers.get("x-plate-source"), "faa");
    assert.equal(r.headers.get("cache-control"), "public, max-age=300", "the legacy cycle-less URL is never cached for long");
    assert.ok(Buffer.from(await r.arrayBuffer()).toString("latin1").startsWith("%PDF-"));
    const again = await fetch(`${base}/api/data/plates/KAUS/00556IL18L.PDF`);
    assert.equal(again.headers.get("x-plate-source"), "tmp");
    assert.deepEqual(calls, ["https://aeronav.faa.gov/d-tpp/2609/00556IL18L.PDF"]);
    assert.equal((await fetch(`${base}/api/data/plates/KAUS/00999XX.PDF`)).status, 404, "not a KAUS chart: never fetched");
    assert.equal(calls.length, 1);
  });
});

test("GET …/georef reports an honest non-georeference for a chart without procedure symbols", async () => {
  await withServer(async (base) => {
    const j = await (await fetch(`${base}/api/data/plates/KAUS/00556IL18L.PDF/georef?proc=I18L`)).json();
    assert.equal(j.georeferenced, false);
    assert.equal(typeof j.reason, "string");
    assert.equal(j.corners, null);
    assert.equal(j.proc, "I18L");
    assert.equal(j.cycle, "2609");
    assert.equal(j.pdfUrl, "/api/data/plates/cycle/2609/KAUS/00556IL18L.PDF");
    assert.equal((await fetch(`${base}/api/data/plates/KAUS/00556IL18L.PDF/georef`)).status, 400);
  });
});

test("GET /api/data/procedures/flight/:callsign: filed DP/STAR auto-matched; approaches only suggested", async () => {
  await withServer(async (base) => {
    const j = await (await fetch(`${base}/api/data/procedures/flight/SWA1234`)).json();
    assert.equal(j.planSource, "FILED_FAA");
    assert.equal(j.filed.dp.id, "AUS7");
    assert.equal(j.filed.dp.transition, "JCT");
    assert.equal(j.filed.dp.name, "AUSTIN SEVEN");
    assert.equal(j.filed.star.id, "BLEWE5");
    assert.equal(j.filed.star.transition, "ACT");
    assert.equal(j.filed.star.charts[0].pdf, "00556BLEWE.PDF");
    assert.equal(j.suggestedApproaches[0].id, "I18L");
    assert.equal(j.wind.dirDeg, 160);
    assert.equal(j.approachHonesty, APPROACH_HONESTY);
    // no SWIM plan: airports from the client's predicted plan, nothing "filed"
    const k = await (await fetch(`${base}/api/data/procedures/flight/UAL9?arr=KAUS`)).json();
    assert.equal(k.planSource, "CLIENT_PLAN");
    assert.equal(k.filed.dp, null);
    assert.equal(k.filed.star, null);
    assert.match(k.filed.note, /No filed plan shown/);
    assert.equal(k.suggestedApproaches[0].id, "I18L");
    assert.equal((await fetch(`${base}/api/data/procedures/flight/%20`)).status, 400);
  });
});

// ── runway state (2026-10-14): which runway, from position + track ─────────
test("GET /api/data/procedures/runway: a fix on the 18L centreline at KAUS = lined up / taking off on 18L; bad input 400", async () => {
  const { runwayEnds } = await import("./runwayDetect");
  const e = runwayEnds(kaus).find((x) => x.id === "18L");
  assert.ok(e, "fixture KAUS codes runway 18L");
  const h = (e!.headingTrue * Math.PI) / 180;
  const lat = e!.lat + (300 * Math.cos(h)) / 110_540;
  const lon = e!.lon + (300 * Math.sin(h)) / (111_320 * Math.cos((e!.lat * Math.PI) / 180));
  await withServer(async (base) => {
    const q = (extra: string) => `${base}/api/data/procedures/runway?lat=${lat}&lon=${lon}&trk=${e!.headingTrue}&gnd=1${extra}`;
    const lined = await (await fetch(q("&gsKt=0"))).json();
    assert.equal(lined.airport.icao, "KAUS");
    assert.deepEqual(lined.current, { state: "LINED_UP", runway: "18L", label: "Lined up on runway 18L" });
    assert.match(lined.honesty, /not an ATC runway assignment/);
    assert.equal(lined.notForNavigation, NOT_FOR_NAVIGATION);
    // ATC block rides the same response: on 18L = the KAUS tower for 18L
    assert.equal(lined.atc.phase, "RUNWAY");
    assert.equal(lined.atc.airport, "KAUS");
    assert.ok(lined.atc.entries.length >= 1 && lined.atc.entries.every((e: { role: string }) => e.role === "Tower"));
    assert.match(lined.atc.honesty, /not public/);
    const roll = await (await fetch(q("&gsKt=120"))).json();
    assert.equal(roll.current.state, "TAKEOFF_ROLL");
    const across = await (await fetch(`${base}/api/data/procedures/runway?lat=${lat}&lon=${lon}&trk=${(e!.headingTrue + 90) % 360}&gnd=1&gsKt=10`)).json();
    assert.equal(across.current, null, "crossing the runway is not a runway state");
    assert.equal((await fetch(`${base}/api/data/procedures/runway?lat=abc&lon=1`)).status, 400);
  });
});

// ── REGRESSION 2026-12-06: "the approach plates were showing an old cycle" ───
// Measured: the plate URL carried no cycle, was cached max-age=86400, and FAA
// PDF names repeat across cycles (00375CIITY.PDF is in d-tpp/2611 AND 2612), so
// a browser kept the previous cycle's plate for up to a day after each rollover.
// (The server side was never the cause: DtppStore re-checks cycleAt(now) on every
// get(); this test also pins that a long-running store loads the new cycle.)
test("plate cache helpers: immutable only for the served cycle; JSON never cached past the cycle's expiry", () => {
  assert.equal(plateUrl("KAUS", "00556IL18L.PDF", "2612"), "/api/data/plates/cycle/2612/KAUS/00556IL18L.PDF");
  assert.equal(plateUrl("KAUS", "00556IL18L.PDF", null), "/api/data/plates/KAUS/00556IL18L.PDF");
  assert.equal(plateCacheControl("2612", "2612"), PLATE_IMMUTABLE);
  assert.equal(plateCacheControl("2611", "2612"), "public, max-age=300");
  assert.equal(plateCacheControl(null, "2612"), "public, max-age=300");
  const exp = "2026-12-24T09:01:00.000Z";
  assert.equal(cycleBoundedCacheControl(exp, Date.parse(exp) - 600_000), "public, max-age=600", "10 min before rollover: 10 min, not an hour");
  assert.equal(cycleBoundedCacheControl(exp, Date.parse(exp) - 86_400_000), "public, max-age=3600");
  assert.equal(cycleBoundedCacheControl(exp, Date.parse(exp) + 1), "public, max-age=0");
});

test("cycle rolls while the process stays up: the URL handed out changes, the old pinned URL is redirected, never served the new bytes as immutable", async () => {
  const cycA = cycleAt(Date.UTC(2026, 8, 30, 12));                 // 2609 in the fixture's terms
  let t = Date.parse(cycA.expires) - 30 * 60_000;                   // 30 min before the rollover
  const metaFor = (ident: string) => META.replace('cycle="2609"', `cycle="${ident}"`);
  const metaCalls: string[] = [];
  const d = new DtppStore({
    now: () => t,
    // the same metafile (same PDF names) for both cycles, as the FAA's really are
    fetchImpl: (async (u: string | URL | Request) => {
      const url = String(u);
      metaCalls.push(url);
      const m = /d-tpp\/(\d{4})\/xml_data/.exec(url);
      return m ? new Response(metaFor(m[1]), { status: 200 }) : new Response("no", { status: 404 });
    }) as typeof fetch,
  });
  d._setIndex(dtpp, cycA);
  const cifp = new CifpStore({ now: () => Date.UTC(2026, 8, 30, 12), fetchImpl: (async () => { throw new Error("no network in tests"); }) as typeof fetch });
  cifp._setIndex(idx, cycA);
  const pdfCalls: string[] = [];
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "proc-rollover-"));
  const plates = new PlateCache({ r2: null, dir, fetchImpl: (async (u: string | URL | Request) => { pdfCalls.push(String(u)); return new Response(synthPdf(), { status: 200 }); }) as typeof fetch });
  const app = express();
  registerProcedureRoutes(app, { cifp, dtpp: d, plates, now: () => t, filedPlan: () => null, metar: async () => null });
  const srv = app.listen(0);
  await new Promise<void>((r) => srv.once("listening", () => r()));
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  try {
    // before the rollover: pinned to A, immutable, the JSON capped at the 30 min left
    const r1 = await fetch(`${base}/api/data/procedures/KAUS`);
    assert.equal(r1.headers.get("cache-control"), "public, max-age=1800");
    const urlA = (await r1.json()).stars[0].charts[0].url as string;
    assert.equal(urlA, `/api/data/plates/cycle/${cycA.ident}/KAUS/00556BLEWE.PDF`);
    const pA = await fetch(base + urlA);
    assert.equal(pA.status, 200);
    assert.equal(pA.headers.get("cache-control"), PLATE_IMMUTABLE);
    assert.equal(pA.headers.get("x-plate-cycle"), cycA.ident);

    // the cycle rolls; the process stays up; the next request loads the new metafile
    t = Date.parse(cycA.expires) + 60_000;
    const cycB = cycleAt(t);
    assert.notEqual(cycB.ident, cycA.ident);
    const urlB = (await (await fetch(`${base}/api/data/procedures/KAUS`)).json()).stars[0].charts[0].url as string;
    assert.equal(urlB, `/api/data/plates/cycle/${cycB.ident}/KAUS/00556BLEWE.PDF`, "the URL the client is given changes with the cycle");
    assert.ok(metaCalls.some((u) => u.includes(`/d-tpp/${cycB.ident}/xml_data/`)), "a long-running store loaded the new cycle's metafile");

    // the old pinned URL: redirected to B, no-store; never B's bytes under A's URL
    const old = await fetch(base + urlA, { redirect: "manual" });
    assert.equal(old.status, 302);
    assert.equal(old.headers.get("location"), urlB);
    assert.equal(old.headers.get("cache-control"), "no-store");
    assert.notEqual(old.headers.get("content-type"), "application/pdf");
    const oldGeo = await fetch(`${base}${urlA}/georef?proc=BLEWE5`, { redirect: "manual" });
    assert.equal(oldGeo.status, 302);
    assert.equal(oldGeo.headers.get("location"), `${urlB}/georef?proc=BLEWE5`);

    // B's URL serves B, immutable; the PDF was fetched once per cycle from that cycle's FAA path
    const pB = await fetch(base + urlB);
    assert.equal(pB.headers.get("cache-control"), PLATE_IMMUTABLE);
    assert.equal(pB.headers.get("x-plate-cycle"), cycB.ident);
    assert.deepEqual(pdfCalls, [
      `https://aeronav.faa.gov/d-tpp/${cycA.ident}/00556BLEWE.PDF`,
      `https://aeronav.faa.gov/d-tpp/${cycB.ident}/00556BLEWE.PDF`,
    ]);
    assert.equal((await fetch(`${base}/api/data/plates/cycle/26x9/KAUS/00556BLEWE.PDF`)).status, 400);
  } finally {
    srv.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});


// ── 2026-12-09: the not-for-navigation notice on every plate answer ─────────────────────────────────────
// The JSON routes carried notForNavigation; the PDF answers, the redirect and the JSON errors of the two
// plate routes did not, so a plate opened in a new tab, saved or forwarded travelled without it.
test("every answer of both plate routes carries the not-for-navigation notice, and the PDF its d-TPP cycle", async () => {
  const now = Date.UTC(2026, 8, 30, 12);
  const cycle = cycleAt(now);
  const notice = (r: Response, what: string) => {
    assert.equal(r.headers.get("x-not-for-navigation"), NOT_FOR_NAVIGATION_HEADER, `${what}: X-Not-For-Navigation`);
  };
  const withCycle = (r: Response, what: string) => {
    notice(r, what);
    assert.equal(r.headers.get("x-faa-cycle"), cycle.ident, `${what}: X-FAA-Cycle`);
    assert.equal(r.headers.get("x-faa-cycle-effective"), `${cycle.effective}/${cycle.expires}`, `${what}: X-FAA-Cycle-Effective`);
  };
  const jsonNotice = async (r: Response, status: number, what: string) => {
    assert.equal(r.status, status, what);
    notice(r, what);
    assert.equal((await r.json()).notForNavigation, NOT_FOR_NAVIGATION, `${what}: the JSON error's notForNavigation field`);
  };

  // the header value is the same notice, in ASCII (a header cannot carry the em dash)
  assert.ok(/^[\x20-\x7e]+$/.test(NOT_FOR_NAVIGATION_HEADER));
  assert.equal(NOT_FOR_NAVIGATION_HEADER, NOT_FOR_NAVIGATION.replace("—", "-"));

  await withServer(async (base) => {
    const pinned = `${base}/api/data/plates/cycle/${cycle.ident}/KAUS/00556IL18L.PDF`;
    const legacy = `${base}/api/data/plates/KAUS/00556IL18L.PDF`;
    const miss = await fetch(pinned);
    assert.equal(miss.status, 200);
    assert.equal(miss.headers.get("x-plate-source"), "faa");
    withCycle(miss, "pinned, cache miss");
    const hit = await fetch(pinned);
    assert.equal(hit.headers.get("x-plate-source"), "tmp");
    withCycle(hit, "pinned, cache hit");
    const lhit = await fetch(legacy);
    assert.equal(lhit.status, 200);
    withCycle(lhit, "cycle-less URL");
    // a conditional request: the server never answers 304 (res.end, no validator); it answers 200 with the notice
    const cond = await fetch(pinned, { headers: { "if-none-match": "*", "if-modified-since": new Date(now).toUTCString() } });
    assert.equal(cond.status, 200);
    withCycle(cond, "conditional request");
    // the redirect from another cycle to the served one
    const red = await fetch(`${base}/api/data/plates/cycle/2610/KAUS/00556IL18L.PDF`, { redirect: "manual" });
    assert.equal(red.status, 302);
    withCycle(red, "redirect to the served cycle");
    // errors
    await jsonNotice(await fetch(`${base}/api/data/plates/cycle/26x9/KAUS/00556IL18L.PDF`), 400, "bad cycle");
    await jsonNotice(await fetch(`${base}/api/data/plates/KAUS/not-a-pdf`), 400, "bad name");
    await jsonNotice(await fetch(`${base}/api/data/plates/cycle/${cycle.ident}/KAUS/bad%20name.PDF`), 400, "bad name, pinned");
    const nf = await fetch(`${base}/api/data/plates/KAUS/00999XX.PDF`);
    assert.equal(nf.headers.get("x-faa-cycle"), cycle.ident, "a 404 names the cycle it looked in");
    await jsonNotice(nf, 404, "not a chart");
    await jsonNotice(await fetch(`${base}/api/data/plates/cycle/${cycle.ident}/KAUS/00999XX.PDF`), 404, "not a chart, pinned");
  });

  // 503 (d-TPP unavailable) and 502 (the plate fetch fails)
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "proc-notice-"));
  const down = (async () => new Response("down", { status: 503 })) as typeof fetch;
  const cifp = new CifpStore({ now: () => now, fetchImpl: down });
  cifp._setIndex(idx, cycle);
  const noDtpp = new DtppStore({ dir: path.join(dir, "none"), now: () => now, fetchImpl: down });
  const okDtpp = new DtppStore({ dir: path.join(dir, "ok"), now: () => now, fetchImpl: down });
  okDtpp._setIndex(dtpp, cycle);
  const serve = async (d: DtppStore, fn: (base: string) => Promise<void>) => {
    const app = express();
    const plates = new PlateCache({ r2: null, dir: fs.mkdtempSync(path.join(dir, "p-")), fetchImpl: down });
    registerProcedureRoutes(app, { cifp, dtpp: d, plates, now: () => now, filedPlan: () => null, metar: async () => null }, { rollover: false });
    const srv = app.listen(0);
    await new Promise<void>((r) => srv.once("listening", () => r()));
    try { await fn(`http://127.0.0.1:${(srv.address() as AddressInfo).port}`); } finally { srv.close(); }
  };
  try {
    await serve(noDtpp, async (base) => {
      await jsonNotice(await fetch(`${base}/api/data/plates/KAUS/00556IL18L.PDF`), 503, "d-TPP unavailable");
      await jsonNotice(await fetch(`${base}/api/data/plates/cycle/${cycle.ident}/KAUS/00556IL18L.PDF`), 503, "d-TPP unavailable, pinned");
    });
    await serve(okDtpp, async (base) => {
      const r = await fetch(`${base}/api/data/plates/cycle/${cycle.ident}/KAUS/00556IL18L.PDF`);
      assert.equal(r.headers.get("x-faa-cycle"), cycle.ident);
      await jsonNotice(r, 502, "plate fetch failed");
      await jsonNotice(await fetch(`${base}/api/data/plates/KAUS/00556IL18L.PDF`), 502, "plate fetch failed, cycle-less");
    });
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
