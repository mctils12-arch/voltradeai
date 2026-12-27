import { test } from "node:test";
import assert from "node:assert/strict";
import {
  RAIL_LINE_STYLE, RAIL_LAYER_ID, RAIL_NET_ORDER, RAIL_NET_COLOR, RAIL_PASSENGER_LABEL, RAIL_STRACNET_LABEL, RAIL_MAX_FEATURES,
  RAIL_TRAIN_MATCH_M, addRailLayer, removeRailLayer, railDetail, railLegendRows, railLayerDef, railColorExpression, railMarks,
  railStatusNote, nearestTrack, trainTrackFact, inRailCoverage, railFeaturesNear, type RailGeomFeature,
} from "./railNetwork.ts";
import { lineSpecFor, importanceOf } from "./lineHierarchy.ts";
import { traceIdentity } from "./lineTrace.ts";
import { readFileSync } from "node:fs";

test("registered in the line hierarchy under its layer id; importance from the build's tier only", () => {
  assert.equal(lineSpecFor(RAIL_LAYER_ID), RAIL_LINE_STYLE);
  assert.equal(RAIL_LINE_STYLE.family, "rail");
  assert.equal(importanceOf(RAIL_LINE_STYLE.importance, { tr: 3 }), 1);
  assert.ok(importanceOf(RAIL_LINE_STYLE.importance, { tr: 2 }) > importanceOf(RAIL_LINE_STYLE.importance, { tr: 1 }));
  assert.equal(importanceOf(RAIL_LINE_STYLE.importance, { tr: 0 }), 0);
  assert.equal(importanceOf(RAIL_LINE_STYLE.importance, {}), 0, "no tier is the lowest, never guessed upward");
});

test("trace identity is the railroads' own line name, else the one FRA arc", () => {
  assert.deepEqual(traceIdentity(RAIL_LINE_STYLE, { ln: "BNSF · TRANSCON", id: 1 }), { key: "ln", value: "BNSF · TRANSCON" });
  assert.deepEqual(traceIdentity(RAIL_LINE_STYLE, { id: 717201 }), { key: "id", value: "717201" });
});

test("map colour and legend read the same table, one row per drawn class", () => {
  const rows = railLegendRows();
  assert.deepEqual(rows.map((r) => r.n), [...RAIL_NET_ORDER]);
  const expr = railColorExpression();
  for (const r of rows) {
    const i = expr.indexOf(r.n);
    assert.ok(i > 0, `class ${r.n} in the colour expression`);
    assert.equal(expr[i + 1], RAIL_NET_COLOR[r.n]);
  }
  const def = railLayerDef() as { type: string; "source-layer": string; paint: Record<string, unknown> };
  assert.equal(def.type, "line");
  assert.equal(def["source-layer"], "rail");
  assert.ok(Array.isArray(def.paint["line-width"]));
});

test("add then remove leaves no layer and no source (Law IV teardown)", () => {
  const layers = new Map<string, unknown>(), sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); }, removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => layers.get(id), addLayer: (d: { id: string }) => { layers.set(d.id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addRailLayer(map, "https://x/tiles/rail_network.pmtiles");
  assert.ok(layers.size >= 1 && sources.size === 1);
  assert.match(String((sources.get("rail_network") as { url: string }).url), /^pmtiles:\/\//);
  assert.equal(removeRailLayer(map), true);
  assert.equal(layers.size, 0);
  assert.equal(sources.size, 0);
});

test("card decodes FRA codes from the data dictionary and says 'none listed' for what FRA leaves blank", () => {
  const c = railDetail({ net: "M", tr: 3, o: "BNSF, XYZ", r: "AMTK", sd: "TRANSCON", tk: 2, p: "A", sn: "S", km: 3.2, st: "KS", c: "US", id: 123 }, "metric");
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(c.title, "TRANSCON");
  assert.match(f["Network class"], /Main line .*FRA NET M/);
  assert.match(f["Owner / operator"], /^BNSF \(BNSF Railway\), XYZ:/);
  assert.equal(f["Trackage rights"], "AMTK (Amtrak)");
  assert.equal(f["Main-line tracks"], "2");
  assert.equal(f["Passenger service"], RAIL_PASSENGER_LABEL.A);
  assert.equal(f["Strategic network"], RAIL_STRACNET_LABEL.S);
  assert.equal(f["Length of this segment"], "3.2 km");
  assert.match(f["Positional accuracy"], /1:24,000/);
  assert.match(Object.fromEntries(railDetail({ net: "M", c: "MX" }).facts.map((x) => [x.label, x.value]))["Positional accuracy"], /not stated by FRA outside the US/);
  const blank = Object.fromEntries(railDetail({ net: "Y", tk: 0 }, "imperial").facts.map((x) => [x.label, x.value]));
  assert.equal(blank["Owner / operator"], "none listed by FRA");
  assert.equal(blank["Passenger service"], "none listed by FRA");
  assert.match(blank["Main-line tracks"], /not stated/);
  assert.equal(blank["Strategic network"], "not on STRACNET");
  // an undefined code is shown as published, never guessed
  assert.match(Object.fromEntries(railDetail({ net: "Q", p: "Z" }).facts.map((x) => [x.label, x.value]))["Passenger service"], /FRA code Z/);
  assert.equal(railMarks("UP, PVTX"), "UP (Union Pacific Railroad), PVTX");
});

test("status note states North America only, counts and the read date", () => {
  const s = railStatusNote({ as_of: { narn: "2026-12-16" }, summary: { count: 3, total_km: 100, by_country: { US: 2, CA: 1 } } }, "metric");
  assert.match(s, /North America only/);
  assert.match(s, /US 2, Canada 1/);
  assert.match(s, /2026-12-16/);
});

const track = (coords: number[][], props: Record<string, unknown> = {}): RailGeomFeature =>
  ({ properties: props as never, geometry: { type: "LineString", coordinates: coords } });

test("nearestTrack measures real metres to the segment and refuses beyond the match distance", () => {
  // a north-south track at lon -100; 0.0003° of longitude at 40°N ≈ 25.5 m
  const t = track([[-100, 39.99], [-100, 40.01]], { ln: "UP · TEST" });
  const near = nearestTrack(-100.0003, 40, [t]);
  assert.ok(near && Math.abs(near.meters - 25.5) < 1.5, `≈25.5 m, got ${near?.meters}`);
  assert.equal(nearestTrack(-100.003, 40, [t]), null, "≈255 m away is not on the track");
  // the nearer of two lines wins
  const t2 = track([[-100.0001, 39.99], [-100.0001, 40.01]], { ln: "BNSF · OTHER" });
  assert.equal(nearestTrack(-100.00012, 40, [t, t2])?.props.ln, "BNSF · OTHER");
});

test("train card track row: outside coverage, layer off, none near, and the named line with its distance", () => {
  // the live trains today are Finland/Norway: outside the FRA network, said plainly
  assert.equal(inRailCoverage(24.94, 60.17), false);
  assert.match(trainTrackFact(24.94, 60.17, null).value, /outside our track coverage/);
  assert.match(trainTrackFact(-100, 40, null).value, /turn on the Rail network layer/);
  assert.match(trainTrackFact(-100.01, 40, [track([[-100, 39.99], [-100, 40.01]])], "metric").value, new RegExp(`no mapped track within ${RAIL_TRAIN_MATCH_M} m`));
  const v = trainTrackFact(-100.0003, 40, [track([[-100, 39.99], [-100, 40.01]], { ln: "UP · TEST" })], "metric").value;
  assert.match(v, /^UP · TEST, 2[56] m from the reported position/);
});

test("railFeaturesNear: null when the rail layer is not on the map, else the drawn features around the point", () => {
  const off = { getLayer: () => undefined, project: () => ({ x: 0, y: 0 }), queryRenderedFeatures: () => [] };
  assert.equal(railFeaturesNear(off, { lng: -100, lat: 40 }), null);
  let box: unknown = null;
  const on = {
    getLayer: () => ({}), project: () => ({ x: 100, y: 50 }),
    queryRenderedFeatures: (b: [[number, number], [number, number]], o: { layers: string[] }) => { box = b; assert.deepEqual(o.layers, [RAIL_LAYER_ID]); return [track([[0, 0], [1, 1]])]; },
  };
  assert.equal(railFeaturesNear(on, { lng: -100, lat: 40 })?.length, 1);
  assert.deepEqual(box, [[76, 26], [124, 74]]);
});

test("build cap mirrors the client's declared cap", () => {
  const py = readFileSync(new URL("../../../scripts/rail_network_build.py", import.meta.url), "utf8");
  assert.match(py, new RegExp(`MAX_FEATURES = ${RAIL_MAX_FEATURES}\\b`));
});

test("no card, for any decoded code, reads like filler to the harness (its /NaN/i also matches inside words)", () => {
  const filler = /\bunknown\b|NaN|undefined|\bnull\b/i;
  for (const net of [...RAIL_NET_ORDER, undefined]) {
    for (const p of [...Object.keys(RAIL_PASSENGER_LABEL), undefined]) {
      for (const sn of ["S", "C", undefined]) {
        for (const c of ["US", "CA", "MX", undefined]) {
          const card = railDetail({ net, p, sn, c, o: "BNSF, UP, CN, CPKC, CSXT, NS, AMTK, VIA", r: "AMTK", tk: 1, km: 2, tr: 2 }, "metric");
          const text = [card.title, card.subtitle, card.body, ...card.facts.map((f) => `${f.label} ${f.value}`)].join(" ");
          assert.equal(filler.exec(text), null, `${net}/${p}/${sn}/${c}: ${filler.exec(text)?.[0]}`);
        }
      }
    }
  }
});
