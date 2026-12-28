// The filed plan of a plane with no signal: its words, its frame, its card.
// Run: npx tsx --test client/src/lib/air/filedPlan.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { NOT_LIVE_NOTE, NO_SIGNAL_WHY, arrivalLine, arrivalText, departureLine, filedBarText, normalizeFiled, routeBounds, routeFitPadding, type FiledTimes } from "./filedPlan.js";
import { decidePlaneFind, filedSeed, filedShownNote, type FindFiledPlan, type PlaneFindAnswer } from "./planeFind.js";
import { createPlanRouteStore } from "./planRouteController.js";
import { normalizePlan } from "./flightPlan.js";
import { NoSignalBarText, NoSignalPlan } from "../../components/NoSignalPlan.tsx";

const { createElement } = React;
(globalThis as { React?: unknown }).React = React; // tsx compiles JSX to React.createElement here; Vite's build imports it itself

const NOW = Date.UTC(2026, 11, 27, 18, 0); // 1:00 PM in Charlotte
const MIN = 60_000;
const CLT = { mode: "local" as const, localZone: "America/New_York" };
const f = (o: Partial<FiledTimes> = {}): FiledTimes => ({
  callsign: "N843S", departureMs: NOW + 30 * MIN, arrivalMs: NOW + 125 * MIN, arrivalActual: false, status: "PROPOSED", phase: "upcoming", updatedMs: NOW, ...o,
});

test("times read in local time by default, in Zulu or the destination's clock when that is the setting", () => {
  assert.deepEqual(departureLine(f(), NOW, CLT), { label: "Departs", value: "1:30 PM EST, in 30 min" });
  assert.equal(arrivalText(f(), NOW, CLT), "ETA 3:05 PM EST, in 2 h 5 min");
  assert.equal(arrivalText(f(), NOW, { mode: "zulu" }), "ETA 20:05Z, in 2 h 5 min");
  assert.equal(arrivalText(f(), NOW, { mode: "dest", destZone: "America/Denver" }), "ETA 1:05 PM MST at destination, in 2 h 5 min");
});

test("a time that has passed is never called an ETA, and 'departed' needs the FAA to say so", () => {
  const past = { departureMs: NOW - 60 * MIN, arrivalMs: NOW - 5 * MIN };
  assert.equal(departureLine(f({ ...past, phase: "underway" }), NOW, CLT)?.label, "Departed");
  assert.equal(departureLine(f({ ...past, phase: "upcoming" }), NOW, CLT)?.label, "Was due to leave");
  assert.equal(arrivalLine(f(past), NOW, CLT).label, "Was due");
  assert.equal(arrivalLine(f({ ...past, arrivalActual: true }), NOW, CLT).label, "Landed");
  assert.deepEqual(arrivalLine(f({ arrivalMs: null }), NOW, CLT), { label: "ETA", value: "not on file yet" });
  assert.equal(departureLine(f({ departureMs: null }), NOW, CLT), null);
});

test("the phone bar's one line fits a 390 px screen", () => {
  const s = filedBarText("KCLT → KTEB", f(), NOW, CLT);
  assert.equal(s, "KCLT → KTEB filed · ETA 3:05 PM EST");
  assert.ok(s.length <= 41, "about 41 characters of 12.5 px mono fit beside the clear button");
  assert.equal(filedBarText(null, f({ arrivalMs: null }), NOW, CLT), "Filed plan · no ETA yet");
});

test("the wire's filed block is validated, never guessed", () => {
  assert.equal(normalizeFiled(null), null);
  assert.equal(normalizeFiled({ arrivalMs: 5 }), null, "no callsign, no plan");
  assert.deepEqual(normalizeFiled({ callsign: "n1", phase: "warp", arrivalMs: "5" }),
    { callsign: "N1", departureMs: null, arrivalMs: null, arrivalActual: false, status: null, phase: "undated", updatedMs: null });
  assert.equal(normalizePlan({ source: "FILED_FAA", points: [] })?.filed, undefined, "an ordinary plan has none");
});

test("framing: the whole route, the short way over the date line, clear of the card", () => {
  assert.equal(routeBounds([{ lat: 1, lon: 1 }]), null);
  assert.deepEqual(routeBounds([{ lat: 35, lon: -81 }, { lat: 41, lon: -74 }]), [[-81, 35], [-74, 41]]);
  const pac = routeBounds([{ lat: 35, lon: 170 }, { lat: 45, lon: -170 }, { lat: 47, lon: -122 }])!;
  assert.deepEqual([pac[0][0], pac[1][0]], [170, 238]);
  assert.equal(routeFitPadding(1440, 800, 420).left, 444, "starts to the right of the card");
  for (const [w, h, c] of [[390, 700, 0], [360, 520, 0], [768, 900, 420], [1440, 800, 1400]]) {
    const p = routeFitPadding(w, h, c);
    assert.ok(p.left + p.right < w * 0.75 && p.top + p.bottom < h * 0.75, `${w}x${h}: room left for the route`);
  }
});

const plan: FindFiledPlan = {
  callsign: "N843S", departure: "KCLT", arrival: "KTEB", departure_time: NOW + 30 * MIN, arrival_time: NOW + 125 * MIN,
  arrival_actual: false, cruise_alt_ft: 41000, status: "PROPOSED", phase: "upcoming", updated_at: NOW,
};

test("find: a plan on file rides on every no-signal answer; a withheld or missing one never does", () => {
  const base: PlaneFindAnswer = { state: "unknown", filed: "found", filed_plan: plan };
  const seen = { at: NOW - 60 * MIN, lat: 35, lon: -81, alt_ft: null };
  const got = [base, { ...base, state: "last_seen" as const, last_seen: seen, hex: "ab8c8e" }, { ...base, state: "heard" as const, heard: { at: NOW, alt_ft: null, gs_kt: null, has_position: false } }]
    .map((a) => decidePlaneFind("N843S", a, NOW, "imperial"));
  assert.deepEqual(got.map((d) => d.kind), ["unknown", "last_seen", "heard"]);
  for (const d of got) assert.equal(d.kind !== "live" && d.filed, plan);
  for (const filed of ["none", "withheld_ladd", "unavailable"] as const) {
    const d = decidePlaneFind("N843S", { state: "unknown", filed, filed_plan: null }, NOW, "imperial");
    assert.equal(d.kind !== "live" && d.filed, undefined, filed);
  }
  assert.equal(filedShownNote("N843S", plan), "N843S has no live signal. Showing its filed route, KCLT → KTEB.");
});

test("the card: route, times and 'not live' in the readouts' place; the readouts stay mounted and return with a live plan", () => {
  const store = createPlanRouteStore();
  const grid = createElement("div", { id: "grid" });
  const html = (active: boolean) => renderToStaticMarkup(createElement(NoSignalPlan, { store, active, seed: filedSeed(plan), children: grid }));
  assert.match(html(true), /NO LIVE SIGNAL/);
  assert.match(html(true), /KCLT → KTEB/);
  assert.match(html(true), /<dt>ETA<\/dt>|<dt>Was due<\/dt>/);
  assert.ok(html(true).includes(NOT_LIVE_NOTE));
  assert.match(html(true), /<div hidden=""><div id="grid">/);
  assert.equal(html(false), '<div><div id="grid"></div></div>', "an ordinary card is unchanged");
  const wire = { source: "FILED_FAA", points: [{ lat: 1, lon: 1 }, { lat: 2, lon: 2 }] };
  store.set({ status: "ok", plan: normalizePlan(wire) });
  assert.doesNotMatch(html(true), /NO LIVE SIGNAL/, "the live plan replaced it");
  assert.match(renderToStaticMarkup(createElement(NoSignalBarText, { store: createPlanRouteStore(), active: true, seed: filedSeed(plan), children: "x" })), /KCLT → KTEB filed/);
});

test("the card says each thing once: nothing under the route buttons, no buttons that cannot work, plain words in Details", () => {
  const page = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../../pages/datamap.tsx"), "utf8");
  const row = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../../components/PlannedRoute.tsx"), "utf8");
  assert.match(row, /st\.status === "ok" && plan\?\.filed\) \{[\s\S]{0,420}\} else if \(on && st\.status === "ok" && plan\) \{/, "a filed, not-live plan adds no lines");
  assert.match(page, /const planOnlyCard = unheard != null && !!detail\?\.noSignal\?\.seed;/);
  assert.match(page, /"aircraft" && !planOnlyCard && tripReplay == null && \(\(\) => \{\s*\/\/ DATA-STATE BADGE/, "no ADS-B badge on a plane nobody hears");
  assert.match(page, /if \(planOnlyCard\) return null;/, "no Watch or Follow row");
  assert.match(page, /flown: planOnlyCard \? null : \{/);
  assert.match(page, /subtitle: "filed flight plan", body: NO_SIGNAL_WHY, noSignal,/, "not the search box's sentence");
  for (const t of [NOT_LIVE_NOTE, NO_SIGNAL_WHY]) assert.doesNotMatch(t, /transponder|callsign|lookup|feed|\u2014/i);
});

test("datamap: the filed card opens from Find, folded on a phone, and a stale fix never turns it live", () => {
  const src = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../../pages/datamap.tsx"), "utf8");
  assert.match(src, /if \(d\.kind !== "live" && d\.filed && ans && ans !== "invalid"\) \{[\s\S]{0,240}openFiledPlanRef\.current\(/);
  assert.match(src, /setDetailMin\(!!\(cardFull && detail\?\.noSignal\?\.seed\)\);/);
  // whether it is live is signalGap's one answer: read by the plan request, the card, the bar and the ETA alike
  assert.match(src, /if \(signalRef\.current\.ident\) return null;/);
  assert.match(src, /getFiledIdent: \(\) => signalRef\.current\.ident,/);
  assert.equal(src.match(/active=\{filedIdent != null && tripReplay == null\}/g)?.length, 2, "card and folded bar");
  assert.match(src, /selectedHexLc\(\) \|\| signalRef\.current\.state === "lost"\) return null;/);
  assert.match(src, /s\.state = nextSignalState\(was, own \?/);
  assert.match(src, /syncSignalRef\.current\(\); \/\/ back this instant/);
  assert.match(src, /s\.state = d\?\.noSignal \? "lost" : "live"; resumedAtRef\.current = performance\.now\(\);/, "a new card gets the grace");
  assert.match(src, /if \(!m \|\| !b \|\| !detailRef\.current\?\.noSignal\) return;/, "the camera is moved only on a card opened for the plan");
});
