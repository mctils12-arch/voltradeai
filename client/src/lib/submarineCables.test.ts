// Submarine cables layer helpers (client/src/lib/submarineCables.ts). Run:
// npx tsx --test client/src/lib/submarineCables.test.ts
import { SHAPES_LAYER } from "./leanShapes.ts";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  CABLE_TYPE_ORDER, CABLE_TYPE_COLOR, CABLE_TYPE_LABEL, CABLE_MAX_FEATURES, CABLE_LAYER_IDS, CABLE_SOURCE_ID,
  cableColorExpression, cableLayerDefs, cableDetail, addCableLayers, removeCableLayers, fmtVoltageTag,
  parseOsmLengthKm, cableStatusNote, type CableDoc, CABLE_END_LAYER_ID, CABLE_END_SOURCE_ID, CABLE_END_ICON,
  CABLE_EXTRA_LAYER_IDS, CABLE_EXTRA_SOURCE_ID, CABLE_EXTRA_MAX_FEATURES, CABLE_LANDING_MAX, CABLE_LANDING_LAYER_ID, CABLE_LANDING_SOURCE_ID,
  CABLE_LANDING_ICON, CABLE_SCHEMATIC_DASH, CABLE_SCHEMATIC_NOTE, cableExtraLayerDefs, cableLandingLayerDef, addCableExtraLayers,
  withoutSuperseded, tgFor, landingDetail, cableExtraStatusNote, type CableExtraDoc, CABLE_EXTRA_ATTRIBUTION,
  CABLE_END_LABEL, CABLE_TRAFFIC_NOTE, NOT_IN_SOURCES, CHIP_MAX_CHARS, chipLength, CABLE_WHY_IT_STOPS, cableApproxLayerDef, addCableApproxLayer, CABLE_APPROX_SOURCE_ID, CABLE_APPROX_LAYER_ID, CABLE_APPROX_DASH, CABLE_APPROX_NOTE, CABLE_STATUS_DASH, CAPACITY_WITHHELD, LINK_COUNTRIES_MAX, cableEndLayerDef, cableEndPoints, fmtDesignCapacity, wikipediaUrl,
} from "./submarineCables.ts";
import { iconNames } from "./mapIcons.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const FILE = path.resolve(here, "../../public/cables/submarine_cables.json");
const doc = JSON.parse(readFileSync(FILE, "utf8"));

test("every type has one colour and one label, and the colours are distinct", () => {
  for (const t of CABLE_TYPE_ORDER) {
    assert.match(CABLE_TYPE_COLOR[t], /^#[0-9a-f]{6}$/i);
    assert.ok(CABLE_TYPE_LABEL[t].length > 3);
  }
  assert.equal(new Set(CABLE_TYPE_ORDER.map((t) => CABLE_TYPE_COLOR[t])).size, CABLE_TYPE_ORDER.length);
});

test("the map's colour expression is built from the same table the legend renders", () => {
  const e = cableColorExpression();
  assert.equal(e[0], "match");
  assert.deepEqual(e[1], ["get", "t"]);
  for (const t of CABLE_TYPE_ORDER) {
    const i = e.indexOf(t);
    assert.ok(i > 1, `${t} missing from the expression`);
    assert.equal(e[i + 1], CABLE_TYPE_COLOR[t]);
  }
  // an unexpected value falls back to the "type not tagged" colour, never a telecom colour
  assert.equal(e[e.length - 1], CABLE_TYPE_COLOR.untagged);
});

test("the client type order equals the file's type_order (the build script's CABLE_TYPES)", () => {
  assert.deepEqual(doc.type_order, [...CABLE_TYPE_ORDER]);
});

test("the committed file: under the declared feature cap, every feature typed, power no longer dropped", () => {
  assert.ok(doc.features.length <= CABLE_MAX_FEATURES, `${doc.features.length} > cap ${CABLE_MAX_FEATURES}`);
  assert.equal(doc.count, doc.features.length);
  const seen: Record<string, number> = {};
  for (const f of doc.features) {
    assert.ok((CABLE_TYPE_ORDER as readonly string[]).includes(f.properties.t), `bad type ${f.properties.t}`);
    seen[f.properties.t] = (seen[f.properties.t] || 0) + 1;
    if (f.properties.st != null) assert.ok(["disused", "planned"].includes(f.properties.st));
    if (f.properties.s != null) assert.ok(doc.systems[f.properties.s], "system index points at a system");
    if (f.properties.wd != null) assert.match(f.properties.wd, /^Q\d+$/);
  }
  assert.ok((seen.power || 0) > 0, "power cables are shown as their own class");
  assert.equal(doc.sources.primary.dropped_power_tagged, 0);
  for (const t of CABLE_TYPE_ORDER) assert.equal(doc.by_type[t].segments, seen[t] || 0, `by_type.${t} matches the features`);
});

test("file size stays under the ~6 MB line where the layer must be tiled instead", () => {
  assert.ok(statSync(FILE).size < 6 * 1024 * 1024, `file is ${statSync(FILE).size} bytes`);
});

test("layer defs: colour = type on all three, dash = status, solid layer excludes every status", () => {
  const d = cableLayerDefs() as Record<string, { id: string; source: string; filter: unknown; paint: Record<string, unknown> }>;
  assert.deepEqual(d.active.filter, ["!", ["has", "st"]]);
  assert.deepEqual(d.disused.filter, ["==", ["get", "st"], "disused"]);
  assert.deepEqual(d.planned.filter, ["==", ["get", "st"], "planned"]);
  for (const k of ["active", "disused", "planned"]) {
    assert.deepEqual(d[k].paint["line-color"], cableColorExpression());
    assert.equal(d[k].source, CABLE_SOURCE_ID);
  }
  assert.ok(Array.isArray(d.disused.paint["line-dasharray"]));
  assert.ok(Array.isArray(d.planned.paint["line-dasharray"]));
  assert.equal(d.active.paint["line-dasharray"], undefined);
});

test("every layer def passes the MapLibre style spec (an invalid paint expression makes MapLibre drop the layer silently)", () => {
  // found 2026-12-07 by the harness battery: a zoom curve nested inside "*" dropped the whole solid layer
  const defs = cableLayerDefs();
  const style = {
    version: 8 as const, sources: { [CABLE_SOURCE_ID]: { type: "geojson" as const, data: { type: "FeatureCollection", features: [] } } },
    layers: Object.values(defs),
  };
  const errors = validateStyleMin(style as never);
  assert.deepEqual(errors.map((e: { message: string }) => e.message), []);
});

test("add then remove leaves no layer and no source behind (teardown on toggle-off)", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addCableLayers(map, { type: "FeatureCollection", features: [], open_ends: [[1, 2, 3, 90]] });
  addCableLayers(map, { type: "FeatureCollection", features: [] }); // idempotent
  assert.equal(layers.size, 4);
  assert.deepEqual([...layers.keys()].sort(), [...Object.values(CABLE_LAYER_IDS), CABLE_END_LAYER_ID].sort());
  assert.equal(sources.size, 2);
  assert.equal((layers.get(CABLE_END_LAYER_ID) as { type: string }).type, "symbol");
  removeCableLayers(map);
  assert.equal(layers.size, 0);
  assert.equal(sources.size, 0);
});

test("the section-end symbol is a registry shape, rotated onward, and its layer passes the style spec", () => {
  assert.ok(iconNames().includes(CABLE_END_ICON), "vt-cable-break is in the one icon registry the legend reads");
  const def = cableEndLayerDef() as { layout: Record<string, unknown> };
  assert.equal(def.layout["icon-image"], CABLE_END_ICON);
  assert.deepEqual(def.layout["icon-rotate"], ["-", ["get", "b"], 90]);
  const style = { version: 8 as const, sources: { [CABLE_END_SOURCE_ID]: { type: "geojson" as const, data: { type: "FeatureCollection", features: [] } } }, layers: [def] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("end points come only from well-formed rows of the file's open_ends", () => {
  const fc = cableEndPoints({ open_ends: [[120, 20, 9, 45], [1, 2], "x", [1, 2, 3, "y"]] });
  assert.deepEqual(fc.features, [{ type: "Feature", properties: { id: 9, b: 45 }, geometry: { type: "Point", coordinates: [120, 20] } }]);
  assert.deepEqual(cableEndPoints(null).features, []);
  // the committed file: every open end is drawn, nothing more
  assert.equal(cableEndPoints(doc).features.length, doc.ends.open);
});

const DOC: CableDoc = {
  systems: [{ rel: 99, name: "NorNed", operator: "TenneT; Statnett", voltage: "450000", from: "Feda", to: "Eemshaven", rating: "700 MW", wikidata: "Q1" }],
  groups: [{ sec: 3, km: 560, land: 2, open: 0, n: "NorNed", cc: ["Netherlands", "Norway"], rel: [99], wd: "Q1" }],
  wikidata: {
    Q1: { qid: "Q1", label: "NorNed", length_km: 580, service_year: 2008, owners: ["Statnett", "TenneT"] },
    Q2: { qid: "Q2", label: "FARICE-1", length_km: 1205, design_gbps: 11000, tg_id: "farice-1" },
  },
};
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

test("card: a power section describes its whole system, every value names its source, lengths through units", () => {
  const c = cableDetail({ t: "power", tb: "power", id: 123, s: 0, g: 0, km: 120.4, n: "NorNed section 2" }, DOC, "metric");
  assert.equal(c.title, "NorNed");
  const f = facts(c);
  assert.equal(f.Type, "Power cable / interconnector");
  assert.equal(f["Type from"], "the power tag (OSM)");
  assert.equal(f["This section"], "NorNed section 2");
  assert.equal(f["Mapped in our source"], "3 sections, 560 km (OSM)");
  assert.equal(f.Operator, "TenneT; Statnett");
  assert.equal(f.Owners, "Statnett, TenneT (Wikidata)");
  assert.equal(f["Ready for service"], "2008 (Wikidata)");
  assert.equal(f.Length, "580 km (Wikidata, whole system)");
  assert.equal(f["Landing points"], "Feda to Eemshaven (OSM)");
  assert.equal(f["Mapped ends reach land in"], "Netherlands, Norway (Natural Earth coastlines)");
  assert.equal(f.Voltage, "450 kV");
  assert.equal(f["Rating (design)"], "700 MW");
  assert.equal(f.Traffic, undefined, "no traffic line on a power cable");
  const multi = cableDetail({ t: "power", id: 5, s: 0 }, { systems: [{ rel: 1, name: "X", rating: "250 MW;440 MW" }] }, "metric");
  assert.equal(facts(multi)["Rating (design)"], "250 MW / 440 MW");
  assert.equal(c.sourceUrl, "https://www.openstreetmap.org/way/123");
  assert.match(c.body, /relation\/99/);
  assert.match(c.body, /skewed to Europe/);
  assert.match(c.body, /Natural Earth/);
  const imp = cableDetail({ t: "power", id: 123, s: 0, g: 0 }, DOC, "imperial");
  assert.equal(facts(imp).Length, "360 mi (Wikidata, whole system)");
  assert.equal(facts(imp)["Mapped in our source"], "3 sections, 348 mi (OSM)");
});

test("card: the asked-for fields no source states are named in one row; never 'unknown'", () => {
  const c = cableDetail({ t: "untagged", id: 7, km: 3.25 }, { systems: [], wikidata: {} }, "metric");
  const f = facts(c);
  assert.equal(c.title, "Type not tagged");
  for (const k of ["Owners", "Ready for service", "Length", "Landing points"]) { assert.equal(f[k], undefined, k); assert.match(f["Not published"], new RegExp(k, "i"), k); }
  assert.ok(!Object.values(f).includes(NOT_IN_SOURCES), "no row says only that it says nothing");
  assert.equal(f["Mapped in our source"], "1 section, 3.3 km (OSM)");
  assert.equal(f["Design capacity"], undefined, "no capacity line on a cable of unknown type");
  assert.ok(!/unknown/i.test(JSON.stringify(c)));
  assert.equal(c.sourceTag, "OSM");
});

test("card: a telecom section that stops at sea says so, shows design capacity as design capacity, and no traffic figure", () => {
  const c = cableDetail({ t: "fibre", id: 8, wd: "Q2", oe: 1, lc: '["Iceland"]', wp: "en:FARICE-1" }, DOC, "metric");
  const f = facts(c);
  assert.equal(c.title, "FARICE-1");
  assert.match(c.subtitle, /mapped section ends at sea/);
  assert.equal(f["Where the map stops"], "One end stops where the source stops charting; the cable continues, its route is not in our source.");
  assert.match(CABLE_END_LABEL, /continues/);
  assert.equal(f["Design capacity"], "11 Tbit/s (Wikidata; design capacity, not traffic)");
  assert.equal(f.Traffic, CABLE_TRAFFIC_NOTE);
  assert.ok(!/\d/.test(f.Traffic), "the traffic line carries no number");
  assert.equal(f["Mapped ends reach land in"], "Iceland (Natural Earth coastlines)");
  assert.match(c.body, /en\.wikipedia\.org\/wiki\/FARICE-1/);
  assert.match(c.body, /submarinecablemap\.com\/submarine-cable\/farice-1/);
  assert.match(c.body, /a link only/);
  const noCap = cableDetail({ t: "telecom", id: 9 }, null, "metric");
  assert.match(facts(noCap)["Not published"], /design capacity/);
  const atTurbine = cableDetail({ t: "power", id: 10, se: '["generator"]' }, null, "metric");
  assert.equal(facts(atTurbine)["Ends at"], "a wind turbine or generator at sea (OSM)");
  assert.equal(facts(atTurbine)["Where the map stops"], undefined);
});

test("card (owner 2026-12-08): compact chips answer owners / since / countries / length, only from stated values, short enough for the chip", () => {
  const c = cableDetail({ t: "power", id: 123, s: 0, g: 0, km: 120.4 }, DOC, "metric");
  assert.deepEqual(c.stats, [
    { label: "Owners", value: "2" },
    { label: "Since", value: "2008" },
    { label: "Nations", value: "2" },
    { label: "Length", value: "580 km" },
  ]);
  // nothing stated: no chip is invented (no blank, dash, "unknown" or "not stated" chip); the mapped length still shows
  const bare = cableDetail({ t: "untagged", id: 7, km: 3.25 }, null, "imperial");
  assert.deepEqual(bare.stats, [{ label: "Mapped", value: "2.0 mi" }]);
  const none = cableDetail({ t: "untagged", id: 7 }, null, "metric");
  assert.deepEqual(none.stats, [], "a card with no stated value has no chip row (it opens with DETAILS expanded)");
  const long = cableDetail({ t: "fibre", id: 3, wd: "Q2" }, DOC, "imperial");
  assert.deepEqual(long.stats.find((s) => s.label === "Length"), { label: "Length", value: "749 mi" });
  for (const card of [c, bare, long]) {
    assert.ok(card.stats.length <= 4, "at most four chips (one row)");
    for (const s of card.stats) assert.ok(s.value.length <= CHIP_MAX_CHARS, `chip ${s.label} "${s.value}" is longer than ${CHIP_MAX_CHARS}`);
    // the harness measured "Countries: 2" cut by 2 px at 1440 and 768 (2026-12-08): labels stay at 7 characters or fewer
    for (const s of card.stats) assert.ok(s.label.length <= 7, `chip label "${s.label}" is longer than 7 characters`);
  }
});

test("chip lengths stay within the chip in both unit systems", () => {
  assert.equal(chipLength(454, "metric"), "454 km");
  assert.equal(chipLength(1205, "metric"), "1.2k km");
  assert.equal(chipLength(20000, "imperial"), "12k mi");
  assert.equal(chipLength(3.25, "metric"), "3.3 km");
  for (const km of [0.4, 9.9, 99, 999, 1000, 9990, 15000, 39000]) for (const u of ["metric", "imperial"] as const)
    assert.ok(chipLength(km, u).length <= CHIP_MAX_CHARS, `${km} ${u}: ${chipLength(km, u)}`);
});

test("card: DETAILS lists the answers in the owner's order of questions", () => {
  const order = (c: { facts: { label: string }[] }, labels: string[]) => labels.map((l) => c.facts.findIndex((f) => f.label === l));
  const tel = cableDetail({ t: "fibre", id: 8, wd: "Q2", oe: 1, lc: '["Iceland"]', km: 40, ow: "Farice", sd: "2004" }, { ...DOC, wikidata: { ...DOC.wikidata, Q2: { ...DOC.wikidata!.Q2, connects: ["Seydisfjordur", "Dunnet Bay"] } } }, "metric");
  // what it is -> who owns it -> where it lands -> when -> design capacity -> the open-water end -> the rest
  const idx = order(tel, ["Type", "Owners", "Landing points", "Ready for service", "Design capacity", "Where the map stops", "Mapped in our source", "Length"]);
  assert.ok(idx.every((i) => i >= 0), `every row present: ${JSON.stringify(idx)}`);
  assert.deepEqual([...idx].sort((a, b) => a - b), idx, `rows in the owner's order: ${JSON.stringify(tel.facts.map((f) => f.label))}`);
  const pow = cableDetail({ t: "power", id: 123, s: 0, g: 0 }, DOC, "metric");
  const pidx = order(pow, ["Type", "Owners", "Landing points", "Ready for service", "Rating (design)"]);
  assert.deepEqual([...pidx].sort((a, b) => a - b), pidx);
});

test("card (Part 3 item 2): Wikipedia infobox facts fill what OSM and Wikidata lack, each labelled with its source", () => {
  const d: CableDoc = {
    wikidata: {
      Q5: { qid: "Q5", label: "FARICE-1", wp: { title: "FARICE-1", revid: 1317395716, owners: ["Farice"],
        landing: [{ name: "Seyðisfjörður, Iceland" }, { name: "Funningsfjørður, Faroe Islands" }, { name: "Dunnet Bay, Scotland" }],
        design_gbps: 720, length_km: 1205, rfs_year: 2004 } },
    },
  };
  const c = cableDetail({ t: "fibre", id: 1, wd: "Q5" }, d, "metric");
  const f = facts(c);
  assert.equal(f.Owners, "Farice (Wikipedia)");
  assert.equal(f["Landing points"], "Seyðisfjörður, Iceland; Funningsfjørður, Faroe Islands; Dunnet Bay, Scotland (Wikipedia)");
  assert.equal(f["Ready for service"], "2004 (Wikipedia)");
  assert.equal(f["Design capacity"], "720 Gbit/s (Wikipedia; design capacity, not traffic)");
  assert.equal(f.Length, "1205 km (Wikipedia, whole system)");
  assert.match(c.body, /article "FARICE-1" \(revision 1317395716, CC BY-SA 4\.0\)/);
  assert.deepEqual(c.stats.map((s) => s.label), ["Owners", "Since", "Length"]);
  // Wikidata wins where both state a value
  const both = cableDetail({ t: "fibre", id: 1, wd: "Q5" }, { wikidata: { Q5: { qid: "Q5", owners: ["X"], wp: { title: "T", revid: 1, owners: ["Y"] } } } }, "metric");
  assert.equal(facts(both).Owners, "X (Wikidata)");
});

test("card (Part 3 item 2): FCC landing countries carry the report and the name-match rule", () => {
  const d: CableDoc = { wikidata: { Q9: { qid: "Q9", label: "MAREA", fcc: { name: "MAREA", report: "FCC DA 25-1072 (circuit capacity data, 31 Dec 2024)", join: "name", foreign_landing: ["Spain"] } } } };
  const f = facts(cableDetail({ t: "fibre", id: 2, wd: "Q9" }, d, "metric"));
  assert.equal(f["US cable, lands abroad in"], "Spain (FCC DA 25-1072 (circuit capacity data, 31 Dec 2024); matched by name)");
});

test("approximate cables (Part 3 item 3): their own dashed layer and source, removed on teardown, style-spec valid", () => {
  const def = cableApproxLayerDef() as { id: string; source: string; paint: Record<string, unknown> };
  assert.equal(def.source, CABLE_APPROX_SOURCE_ID);
  assert.deepEqual(def.paint["line-dasharray"], CABLE_APPROX_DASH);
  for (const st of Object.values(CABLE_STATUS_DASH)) assert.notDeepEqual(st, CABLE_APPROX_DASH, "approximate reads differently from disused/planned");
  const errs = validateStyleMin({ version: 8, sources: { [CABLE_APPROX_SOURCE_ID]: { type: "geojson", data: { type: "FeatureCollection", features: [] } } }, layers: [def] } as never);
  assert.deepEqual(errs, []);
  const layers = new Set<string>(); const sources = new Set<string>();
  const map = {
    getSource: (id: string) => (sources.has(id) ? {} : undefined), addSource: (id: string) => { sources.add(id); }, removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => (layers.has(id) ? {} : undefined), addLayer: (d: { id: string }) => { layers.add(d.id); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addCableLayers(map, { type: "FeatureCollection", features: [] });
  addCableApproxLayer(map, { type: "FeatureCollection", features: [] });
  assert.ok(layers.has(CABLE_APPROX_LAYER_ID) && sources.has(CABLE_APPROX_SOURCE_ID));
  assert.equal(removeCableLayers(map), true);
  assert.equal(layers.size + sources.size, 0, "teardown leaves nothing behind");
});

test("card: an approximate cable says its route is not surveyed, lists where it was drawn through, and links Wikidata", () => {
  const d: CableDoc = { wikidata: { Q618973: { qid: "Q618973", label: "Apollo", owners: ["Apollo SCS"],
    approx: { placed: [{ name: "Bude, Cornwall", how: "coord" }, { name: "Lannion", how: "place", place: "Q12" }], reference: "wikipedia_list" },
    wp: { title: "Apollo (cable system)", revid: 9, landing: [{ name: "Bude, Cornwall" }, { name: "Lannion" }, { name: "Shirley, New York" }] } } } };
  const c = cableDetail({ t: "telecom", id: 1125899907461597, wd: "Q618973", source: "wikipedia", confidence: "approximate", km: 240 }, d, "metric");
  const f = facts(c);
  assert.match(c.subtitle, /approximate path/);
  assert.equal(f.Route, CABLE_APPROX_NOTE);
  assert.match(CABLE_APPROX_NOTE, /not the cable's real route/);
  assert.equal(f["Drawn through"], "Bude, Cornwall; Lannion (coordinates stated in the Wikipedia infobox; each town's Wikidata coordinates, not the landing station's)");
  assert.equal(f["Approximate path length"], "240 km (straight legs; the real cable is longer)");
  assert.equal(f["Mapped in our source"], undefined, "nothing claims an OSM mapping");
  assert.ok(!c.stats.some((s) => s.label === "Mapped"), "no 'Mapped' chip for a drawn estimate");
  assert.equal(c.sourceUrl, "https://www.wikidata.org/wiki/Q618973");
  assert.match(c.sourceTag, /APPROX/);
  assert.ok(!/OpenStreetMap contributors/.test(c.body), "an approximate cable is not credited to OSM");
});

test("status note counts the approximate cables when the page passes them", () => {
  assert.match(cableStatusNote({ approximate_cables: 37 }, "metric"), / 37 more cables that our map source does not chart are drawn as approximate dashed paths between published landing points/);
  assert.ok(!/approximate/.test(cableStatusNote({}, "metric")));
});

test("the committed approximate file: every feature approximate, sourced, outside the OSM id range, with its facts", () => {
  const a = JSON.parse(readFileSync(path.resolve(here, "../../public/cables/submarine_cables_approx.json"), "utf8"));
  assert.equal(a.count, a.features.length);
  assert.ok(a.features.length > 0);
  for (const ft of a.features) {
    const p = ft.properties;
    assert.equal(p.confidence, "approximate");
    assert.ok(p.source in a.source_ids, p.source);
    assert.ok(p.id >= 2 ** 50 && p.id < 2 ** 53, `id ${p.id}`);
    assert.ok(a.wikidata[p.wd]?.approx?.placed?.length >= 2, `${p.wd} has its placed landing points`);
    assert.ok(ft.geometry.coordinates.length >= 2);
  }
  const osmIds = new Set(doc.features.map((ft: { properties: { wd?: string } }) => ft.properties.wd).filter(Boolean));
  for (const ft of a.features) assert.ok(!osmIds.has(ft.properties.wd), `${ft.properties.wd} is already in the OSM file`);
});

test("card (Part 3 item 5): FCC lit capacity is labelled as lit capacity, never traffic; withheld says withheld; planned says planned", () => {
  const fcc = (o: Record<string, unknown>) => ({ wikidata: { Q9: { qid: "Q9", label: "MAREA", fcc: { name: "MAREA", report: "FCC DA 25-1072 (circuit capacity data, 31 Dec 2024)", join: "name", ...o } } } }) as CableDoc;
  const pub = facts(cableDetail({ t: "fibre", id: 2, wd: "Q9" }, fcc({ available_gbps: 178000, planned_gbps: 178000, withheld: false }), "metric"));
  assert.equal(pub["Lit capacity (FCC)"], "178 Tbit/s available capacity reported to the FCC at 31 Dec 2024 (lit capacity, not traffic; FCC DA 25-1072, released 17 Dec 2025)");
  assert.equal(pub["Planned capacity (FCC)"], "178 Tbit/s planned for 31 Dec 2026 (FCC DA 25-1072, released 17 Dec 2025)");
  assert.equal(pub.Traffic, CABLE_TRAFFIC_NOTE, "the traffic line stays: capacity is not traffic");
  const held = facts(cableDetail({ t: "fibre", id: 2, wd: "Q9" }, fcc({ available_gbps: null, planned_gbps: null, withheld: true }), "metric"));
  assert.equal(held["Lit capacity (FCC)"], CAPACITY_WITHHELD);
  assert.match(CAPACITY_WITHHELD, /withheld at the filer's request/);
  assert.equal(held["Planned capacity (FCC)"], undefined);
  const zero = facts(cableDetail({ t: "fibre", id: 2, wd: "Q9" }, fcc({ available_gbps: 0, planned_gbps: 20000, withheld: false }), "metric"));
  assert.match(zero["Lit capacity (FCC)"], /^0 Gbit\/s available capacity/, "a reported zero is shown as zero, not as missing");
  const none = facts(cableDetail({ t: "fibre", id: 2 }, null, "metric"));
  assert.equal(none["Lit capacity (FCC)"], undefined, "no FCC record: no FCC row (US-landing cables only)");
});

test("card (Part 3 item 5): landing countries link out to IODA and Cloudflare Radar, never as this cable's traffic", () => {
  const d: CableDoc = { country_iso: { Iceland: "IS", "Faroe Islands": "FO", Norway: "NO" } };
  const c = cableDetail({ t: "fibre", id: 3, lc: '["Iceland","Faroe Islands","Atlantis"]' }, d, "metric");
  assert.deepEqual(c.links, [
    { label: "Iceland: connectivity (IODA)", href: "https://ioda.inetintel.cc.gatech.edu/country/IS" },
    { label: "Iceland: traffic (Cloudflare Radar)", href: "https://radar.cloudflare.com/is" },
    { label: "Faroe Islands: connectivity (IODA)", href: "https://ioda.inetintel.cc.gatech.edu/country/FO" },
    { label: "Faroe Islands: traffic (Cloudflare Radar)", href: "https://radar.cloudflare.com/fo" },
  ]);
  assert.match(c.body, /never this cable's traffic/);
  const power = cableDetail({ t: "power", id: 4, lc: '["Norway"]' }, d, "metric");
  assert.deepEqual(power.links, [], "internet links only on telecom cables");
  const many = cableDetail({ t: "fibre", id: 5, lc: JSON.stringify(["A", "B", "C", "D", "E"]) }, { country_iso: { A: "AA", B: "BB", C: "CC", D: "DD", E: "EE" } }, "metric");
  assert.equal(many.links.length, 2 * LINK_COUNTRIES_MAX, "the card stays compact");
});

test("the committed file maps every reached country it can to an ISO code", () => {
  const names = new Set<string>();
  for (const ft of doc.features) for (const c of (ft.properties.lc || [])) names.add(c);
  const iso = doc.country_iso || {};
  for (const [n, code] of Object.entries(iso)) { assert.ok(names.has(n) || doc.groups.some((g: { cc?: string[] }) => g.cc?.includes(n)), n); assert.match(String(code), /^[A-Z]{2}$/); }
  assert.ok(Object.keys(iso).length >= names.size * 0.9, `${Object.keys(iso).length} of ${names.size} countries have a code`);
});

test("design capacity and Wikipedia links format without guessing", () => {
  assert.equal(fmtDesignCapacity(12800), "12.8 Tbit/s");
  assert.equal(fmtDesignCapacity(40), "40 Gbit/s");
  assert.equal(fmtDesignCapacity(0.28), "280 Mbit/s");
  assert.equal(fmtDesignCapacity(0), null);
  assert.equal(wikipediaUrl("fr:IFA 2000"), "https://fr.wikipedia.org/wiki/IFA_2000");
  assert.equal(wikipediaUrl("MAREA"), null);
});

test("card: status and an unexpected type value", () => {
  const d = cableDetail({ t: "fibre", tb: "seamark:cable_submarine:category", st: "disused", n: "TAT-8", id: 1 }, null, "metric");
  assert.equal(d.title, "TAT-8");
  assert.match(d.subtitle, /disused/);
  assert.ok(d.facts.some((x) => x.label === "Status" && /Disused/.test(x.value)));
  const odd = cableDetail({ t: "banana", id: 2 }, null, "metric");
  assert.ok(odd.facts[0].value.startsWith("Type not tagged"));
});

test("voltage and length tags parse only what they can read without guessing", () => {
  assert.equal(fmtVoltageTag("400000"), "400 kV");
  assert.equal(fmtVoltageTag("320000;320000"), "320 kV");
  assert.equal(fmtVoltageTag("150000;33000"), "150 kV / 33 kV");
  assert.equal(fmtVoltageTag("high"), null);
  assert.equal(fmtVoltageTag(""), null);
  assert.equal(parseOsmLengthKm("12000"), 12);
  assert.equal(parseOsmLengthKm("12 km"), 12);
  assert.equal(parseOsmLengthKm("about 5km"), null);
  assert.equal(parseOsmLengthKm(undefined), null);
});

test("status note is built from the file's own counts", () => {
  const s = cableStatusNote(doc);
  assert.match(s, /power/);
  assert.match(s, /type not tagged/);
  assert.ok(s.includes(`${doc.by_type.power.segments.toLocaleString("en-US")} power`));
  assert.ok(s.includes(`as of ${String(doc.osm_base).slice(0, 10)}`), "the layer says how old its data is (Law V)");
  assert.match(s, /skewed to Europe/);
  assert.ok(s.includes(`${doc.ends.open.toLocaleString("en-US")} mapped sections stop at sea`), "the status line says how many ends are marked");
});

test("status note states coverage: telecom km mapped from public charts against the quoted world figure, in the user's units", () => {
  const d = { by_type: { fibre: { segments: 1, km: 184145 }, telephone: { segments: 1, km: 546 }, telecom: { segments: 1, km: 50285 }, power: { segments: 2, km: 9 } }, osm_base: "2026-12-07T00:00:00Z" };
  const m = cableStatusNote(d, "metric");
  assert.match(m, /About 235,000 km of telecom cable is mapped from public charts: a part of the world's network \(about 16% of the over 1,500,000 km in service, TeleGeography's public headline figure, early 2026\)/);
  const i = cableStatusNote(d, "imperial");
  assert.match(i, /About 146,000 mi of telecom cable is mapped from public charts: a part of the world.s network \(about 16% of the over 932,000 mi in service/);
  // the committed file's own telecom total is what the live layer states
  const live = cableStatusNote(doc, "metric");
  const telKm = ["fibre", "telephone", "telecom"].reduce((s, t) => s + (doc.by_type[t]?.km || 0), 0);
  assert.ok(live.includes(`About ${(Math.round(telKm / 1000) * 1000).toLocaleString("en-US")} km of telecom cable`), live);
});

test("card: a section that stops at sea says why in plain words and names the chart it was drawn from", () => {
  const c = cableDetail({ t: "fibre", id: 969278574, oe: 1, src: "China MSA Notice No. 931/2021" }, null, "metric");
  const f = facts(c);
  assert.equal(f["Why it stops here"], CABLE_WHY_IT_STOPS);
  assert.match(CABLE_WHY_IT_STOPS, /stops where that chart stops/);
  assert.match(CABLE_WHY_IT_STOPS, /continues/);
  assert.match(CABLE_WHY_IT_STOPS, /nothing is drawn past it/);
  assert.equal(f["Drawn from"], "China MSA Notice No. 931/2021 (as named in OpenStreetMap)");
  const noSrc = facts(cableDetail({ t: "fibre", id: 1, oe: 2 }, null, "metric"));
  assert.equal(noSrc["Drawn from"], "not named in OpenStreetMap");
  const landed = facts(cableDetail({ t: "fibre", id: 2, src: "Bing" }, null, "metric"));
  assert.equal(landed["Why it stops here"], undefined, "only sections that stop at sea carry the explanation");
  assert.equal(landed["Drawn from"], undefined);
  // the committed file carries the chart source only on ways that stop at sea
  for (const ft of doc.features) if (ft.properties.src != null) assert.ok(ft.properties.oe > 0, `way ${ft.properties.id} has src without an open end`);
});

// ── second and third sources (2026-12-15): EMODnet routes + TeleGeography 2022 ──
const EXTRA_FILE = path.resolve(here, "../../public/cables/submarine_cables_extra.json");
const extra: CableExtraDoc = JSON.parse(readFileSync(EXTRA_FILE, "utf8"));
const MERGE_PY = readFileSync(path.resolve(here, "../../../scripts/submarine_cables_merge.py"), "utf8");

test("extra sources: caps equal the merge script's, and the committed file is within them", () => {
  assert.match(MERGE_PY, new RegExp(`^MAX_FEATURES = ${CABLE_EXTRA_MAX_FEATURES}\\b`, "m"));
  assert.match(MERGE_PY, new RegExp(`^MAX_LANDING = ${CABLE_LANDING_MAX}\\b`, "m"));
  assert.ok((extra.features || []).length <= CABLE_EXTRA_MAX_FEATURES && (extra.landing || []).length <= CABLE_LANDING_MAX);
});

test("extra sources: a superseded OSM way is never drawn, and its open-water end goes with it", () => {
  const d = { features: [{ properties: { id: 1 } }, { properties: { id: 2 } }], open_ends: [[0, 0, 1, 90], [1, 1, 2, 90]] };
  const out = withoutSuperseded(d, [1])!;
  assert.deepEqual(out.features!.map((f) => f.properties.id), [2]);
  assert.deepEqual(out.open_ends, [[1, 1, 2, 90]]);
  assert.equal(withoutSuperseded(d, []), d, "nothing to drop: the same object");
  const sup = new Set(extra.superseded?.osm || []);
  const drawn = withoutSuperseded(doc, extra.superseded?.osm)!;
  assert.ok(sup.size > 0 && drawn.features.every((f: { properties: { id: number } }) => !sup.has(f.properties.id)));
});

test("extra sources: line layers and the landing symbol are style-spec valid, the schematic is its own faded dash-dot", () => {
  const defs = cableExtraLayerDefs();
  const style = { version: 8, sources: { [CABLE_EXTRA_SOURCE_ID]: { type: "geojson", data: { type: "FeatureCollection", features: [] } },
    [CABLE_LANDING_SOURCE_ID]: { type: "geojson", data: { type: "FeatureCollection", features: [] } } },
    layers: [...Object.values(defs), cableLandingLayerDef()] };
  assert.deepEqual(validateStyleMin(style as never), []);
  assert.deepEqual((defs.schematic.paint as Record<string, unknown>)["line-dasharray"], CABLE_SCHEMATIC_DASH);
  assert.notDeepEqual(CABLE_SCHEMATIC_DASH, CABLE_APPROX_DASH);
  assert.ok(iconNames().includes(CABLE_LANDING_ICON), "landing symbol comes from the icon registry");
});

test("extra sources: added and torn down with the layer (Law IV teardown)", () => {
  const layers = new Map<string, unknown>(), sources = new Map<string, unknown>();
  const map = { getSource: (i: string) => sources.get(i), addSource: (i: string, s: unknown) => { sources.set(i, s); },
    removeSource: (i: string) => { sources.delete(i); }, getLayer: (i: string) => layers.get(i),
    addLayer: (d: { id: string }) => { layers.set(d.id, d); }, removeLayer: (i: string) => { layers.delete(i); } };
  addCableLayers(map, doc);
  addCableExtraLayers(map, extra);
  for (const id of [...Object.values(CABLE_EXTRA_LAYER_IDS), CABLE_LANDING_LAYER_ID]) assert.ok(layers.has(id), id);
  assert.equal((sources.get(CABLE_EXTRA_SOURCE_ID) as { attribution: string }).attribution, CABLE_EXTRA_ATTRIBUTION);
  // the lines are drawn from tiles cut on request (leanShapes.ts): a source that serves them, and layers that name their part of it
  for (const id of [CABLE_SOURCE_ID, CABLE_EXTRA_SOURCE_ID]) assert.match((sources.get(id) as { tiles: string[] }).tiles[0], new RegExp(`^vt-shapes://${id}/`));
  for (const d of [...Object.values(cableLayerDefs()), ...Object.values(cableExtraLayerDefs()), cableApproxLayerDef()]) assert.equal(d["source-layer"], SHAPES_LAYER);
  assert.ok(removeCableLayers(map));
  assert.equal(layers.size, 0); assert.equal(sources.size, 0);
});

test("extra sources: every TeleGeography line and landing card says schematic / non-commercial", () => {
  const tgf = (extra.features || []).filter((f) => f.properties.source === "telegeography");
  assert.ok(tgf.length > 0 && tgf.every((f) => f.properties.nc === 1 && f.properties.confidence === "schematic"));
  const card = cableDetail(tgf[0].properties as never, { extra });
  assert.ok(card.facts.some((f) => f.label === "Route" && f.value === CABLE_SCHEMATIC_NOTE));
  assert.match(card.sourceTag, /TELEGEOGRAPHY 2022 · SCHEMATIC · NC/);
  assert.match(card.body, /non-commercial/);
  const lid = extra.landing![0][2];
  const lc = landingDetail(lid, extra)!;
  assert.match(lc.sourceTag, /NC/);
  assert.match(lc.body, /CC BY-NC-SA 3\.0/);
});

test("extra sources: TeleGeography facts fill what the line's own sources lack, each labelled as TeleGeography's", () => {
  const x: CableExtraDoc = { telegeography: { c1: { n: "Cable One", ow: "Alpha, Beta", rfs: "2019 May", y: 2019, km: 1200, lp: ["a"] } },
    joins: { osm: { "5": ["c1", "geometry+name"] } }, landing: [[1, 2, "a", "Porto, Portugal", ["c1"], 0]] };
  const p = { t: "fibre", id: 5, km: 40 };
  assert.deepEqual(tgFor(p, x), { id: "c1", rec: x.telegeography!.c1, basis: "geometry+name" });
  const card = cableDetail(p, { extra: x });
  const get = (l: string) => card.facts.find((f) => f.label === l)?.value || "";
  assert.match(get("Owners"), /Alpha, Beta \(TeleGeography 2022, non-commercial licence\)/);
  assert.match(get("Landing points"), /Porto, Portugal \(TeleGeography/);
  assert.match(get("Ready for service"), /2019 May \(TeleGeography/);
  assert.match(get("TeleGeography record"), /route overlap plus the same cable name/);
  assert.match(card.sourceTag, /TELEGEOGRAPHY 2022 \(NC\)/);
  // an unjoined line gets nothing from TeleGeography
  assert.equal(tgFor({ t: "fibre", id: 6 }, x), null);
});

test("extra sources: an EMODnet line names its originator and the OSM ways it replaces", () => {
  const p = { t: "power", id: "e:pcablesnve:1", source: "emodnet", confidence: "source", lyr: "pcablesnve", org: "Norway, NVE",
    n: "HUSNES-STORD", owner: "HAUGALAND KRAFT NETT AS", year: 1982, kv: 300, km: 12.4, osm: "[11,12]" };
  const card = cableDetail(p, {});
  const get = (l: string) => card.facts.find((f) => f.label === l)?.value || "";
  assert.match(get("Data originator"), /Norway, NVE/);
  assert.match(get("Replaces"), /2 OpenStreetMap lines .*11, 12/);
  assert.match(get("Owners"), /HAUGALAND KRAFT NETT AS \(EMODnet\)/);
  assert.match(get("Ready for service"), /1982 \(EMODnet\)/);
  assert.match(get("Voltage"), /300 kV \(EMODnet\)/);
  assert.equal(card.sourceTag, "EMODNET");
});

test("extra sources: status note carries each source's age and the dedupe count, in the user's units", () => {
  const n = cableExtraStatusNote(extra, "metric");
  assert.match(n, /EMODnet charted routes .* read \d{4}-\d{2}-\d{2}/);
  assert.match(n, /TeleGeography's 2022 open release \(non-commercial licence\)/);
  assert.match(cableExtraStatusNote(extra, "imperial"), / mi/);
  assert.equal(cableExtraStatusNote(null), "");
});
