// credits.test.ts — the attributions registry is complete, and the map
// control keeps every credit whose terms require it on screen.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  CREDIT_SOURCES, SITE_PAGE_CREDITS, CREDITS_LINK_HTML, creditsIn, onScreenAttribution,
  withOnScreenAttribution, installCreditFilter, shutCredits, tripwireItems, type SourceSpecLike,
} from "./credits";
import { WELL_ATTRIBUTION } from "./wells";
import { PLATFORM_ATTRIBUTION } from "./offshorePlatforms";
import { REFINERY_ATTRIBUTION } from "./refineries";
import { AERO_ATTRIBUTION } from "./aeroCharts";
import { DAILY_TRUECOLOR_ATTRIB } from "./baseImagery";
import { NOAA_HILLSHADE_ATTRIBUTION } from "./oceanBasemap";
import { CABLE_ATTRIBUTION, CABLE_APPROX_ATTRIBUTION, CABLE_EXTRA_ATTRIBUTION } from "./submarineCables";
import { ASSET_EVENT_ATTRIBUTION } from "./assetEvents";
import { PIPELINE_ATTRIBUTION } from "./pipelines";
import { ROAD_ATTRIBUTION } from "./roads";
import { MINERAL_ATTRIBUTION } from "./criticalMinerals";
import { GEBCO_ATTRIBUTION } from "./seafloorV2";
import { MILKY_WAY_CREDIT } from "./celestial/spaceAssets";
import { STAR_CATALOG_CREDIT } from "./celestial/starCatalog";

const here = dirname(fileURLToPath(import.meta.url));
const SRC = join(here, "..");

function walk(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p, out);
    else if (/\.tsx?$/.test(name) && !/\.test\.tsx?$/.test(name)) out.push(p);
  }
  return out;
}

/** every quoted attribution literal handed to a map source in client/src */
function attributionLiterals(): Array<{ file: string; text: string }> {
  const out: Array<{ file: string; text: string }> = [];
  for (const f of walk(SRC)) {
    const src = readFileSync(f, "utf8");
    for (const m of src.matchAll(/attribution:\s*(?:"([^"]+)"|`([^`]+)`)/g)) {
      out.push({ file: f.slice(SRC.length + 1), text: m[1] ?? m[2] });
    }
  }
  return out;
}

const CONSTANTS = [
  WELL_ATTRIBUTION, PLATFORM_ATTRIBUTION, REFINERY_ATTRIBUTION, AERO_ATTRIBUTION, DAILY_TRUECOLOR_ATTRIB,
  NOAA_HILLSHADE_ATTRIBUTION, CABLE_ATTRIBUTION, CABLE_APPROX_ATTRIBUTION, CABLE_EXTRA_ATTRIBUTION, ASSET_EVENT_ATTRIBUTION,
  PIPELINE_ATTRIBUTION, ROAD_ATTRIBUTION, MINERAL_ATTRIBUTION, GEBCO_ATTRIBUTION, MILKY_WAY_CREDIT, STAR_CATALOG_CREDIT, "© Esri, Maxar, Earthstar Geographics",
];

test("every attribution string on the site is registered (no unregistered source can ship)", () => {
  const lits = attributionLiterals();
  assert.ok(lits.length >= 40, `found ${lits.length} attribution literals — the scan is broken`);
  const missing = [...lits.map((l) => `${l.file}: ${l.text}`).filter((_, i) => creditsIn(lits[i].text).length === 0),
                   ...CONSTANTS.filter((c) => creditsIn(c).length === 0)];
  assert.deepEqual(missing, [], "register these sources in datacore/attributions.json");
});

test("registry rows are complete and every decision carries its reason", () => {
  const ids = new Set<string>();
  for (const s of [...CREDIT_SOURCES, ...SITE_PAGE_CREDITS]) {
    assert.ok(!ids.has(s.id), `duplicate id ${s.id}`); ids.add(s.id);
    assert.ok(s.name && s.license && s.reason.length > 20, `${s.id} incomplete`);
    assert.ok(s.on_screen === "required" || s.on_screen === "credits_page", s.id);
    assert.ok(s.commercial_ok === true || s.commercial_ok === false || s.commercial_ok === null, s.id);
  }
  for (const s of CREDIT_SOURCES) {
    assert.ok(s.credit.length > 3 && s.match.length > 0, `${s.id} needs a credit line and match`);
    if (s.on_screen === "required") assert.ok(s.on_screen_text.trim(), `${s.id} is required on screen but has no on-screen text`);
  }
});

test("credits whose terms require them stay on the map", () => {
  assert.equal(onScreenAttribution("© Esri, Maxar, Earthstar Geographics"), "© Esri, Maxar, Earthstar Geographics");
  assert.equal(onScreenAttribution("© OpenStreetMap contributors, ODbL"), "© OpenStreetMap contributors");
  assert.equal(onScreenAttribution("adsb.lol"), "adsb.lol");
  assert.equal(onScreenAttribution("Weather data © OpenWeatherMap"), "Weather © OpenWeatherMap");
  assert.equal(onScreenAttribution("Surface water © EC JRC/Google"), "Surface water © EC JRC/Google");
  // mixed strings keep exactly their required parts
  assert.equal(onScreenAttribution(PIPELINE_ATTRIBUTION),
    "© OpenStreetMap contributors · Norwegian Offshore Directorate (NLOD) · Contains information provided by the OGA (NSTA)");
  assert.equal(onScreenAttribution(CABLE_ATTRIBUTION), "© OpenStreetMap contributors");
  assert.equal(onScreenAttribution("Bathymetry: NOAA ETOPO1 · Terrain Tiles (Mapzen, AWS Open Data)"), "Terrain: Mapzen, AWS Open Data");
  // safety notices are not credits and never leave the screen
  assert.match(onScreenAttribution(AERO_ATTRIBUTION) ?? "", /NOT FOR NAVIGATION/);
});

test("public-domain, CC0 and link-satisfiable CC BY 4.0 credits move to the Credits page", () => {
  for (const s of [
    "Root-zone soil moisture · SMAP L4 · NASA GIBS/ESDIS (public domain)", DAILY_TRUECOLOR_ATTRIB,
    NOAA_HILLSHADE_ATTRIBUTION, "Wikidata (CC0 1.0)", "Global Energy Monitor (CC BY 4.0)",
    "Place data © GeoNames (CC BY 4.0)", "U.S. EPA UCMR 5, public domain", GEBCO_ATTRIBUTION,
    "HIFLD — U.S. DHS / Oak Ridge National Laboratory (public domain)", ASSET_EVENT_ATTRIBUTION,
    CABLE_APPROX_ATTRIBUTION, "US BOEM (public domain)", STAR_CATALOG_CREDIT,
  ]) assert.equal(onScreenAttribution(s), undefined, s);
});

test("an unregistered attribution is kept verbatim (fail-safe)", () => {
  assert.equal(onScreenAttribution("© Some New Provider 2027"), "© Some New Provider 2027");
  assert.equal(onScreenAttribution(undefined), undefined);
  // case-sensitive: 'EPA' must not match inside ordinary words
  assert.equal(creditsIn("separate prepared tiles").length, 0);
});

test("the addSource seam rewrites attribution and nothing else", () => {
  const seen: SourceSpecLike[] = [];
  const map = { addSource(_id: string, spec: SourceSpecLike) { seen.push(spec); return this; } };
  const undo = installCreditFilter(map);
  map.addSource("a", { type: "raster", tiles: ["x"], attribution: "Wikidata (CC0 1.0)" });
  map.addSource("b", { type: "geojson", data: {}, attribution: "© OpenStreetMap contributors" });
  map.addSource("c", { type: "geojson", data: {} });
  undo();
  map.addSource("d", { type: "geojson", data: {}, attribution: "Wikidata (CC0 1.0)" });
  assert.equal("attribution" in seen[0], false);
  assert.deepEqual(seen[0].tiles, ["x"]);
  assert.equal(seen[1].attribution, "© OpenStreetMap contributors");
  assert.equal(seen[2].attribution, undefined);
  assert.equal(seen[3].attribution, "Wikidata (CC0 1.0)", "undo restores the original addSource");
  const same = { type: "geojson" };
  assert.equal(withOnScreenAttribution(same as SourceSpecLike), same);
});

test("the control's Credits link and the tripwire list", () => {
  assert.match(CREDITS_LINK_HTML, /href="\/credits"/);
  const trip = tripwireItems().map((t) => t.id);
  for (const id of ["gem", "esri-world-imagery", "openweathermap", "sipri-johnston"]) assert.ok(trip.includes(id), id);
  assert.ok(!trip.includes("openstreetmap"));
});

test("the first tap on the credits dot opens the credits, the next one shuts them", () => {
  // MapLibre's own button, as installed: it switches a class and [open] before the browser switches [open] itself
  const lib = readFileSync(join(here, "../../../node_modules/maplibre-gl/src/ui/control/attribution_control.ts"), "utf8").replace(/\s+/g, " ");
  assert.ok(lib.includes("if (this._container.classList.contains('maplibregl-compact-show')) { this._container.setAttribute('open', ''); this._container.classList.remove('maplibregl-compact-show'); } else { this._container.classList.add('maplibregl-compact-show'); this._container.removeAttribute('open'); }"));
  const cls = new Set(["maplibregl-compact", "maplibregl-compact-show"]); let open = true;
  const el = { removeAttribute: () => { open = false; }, classList: { remove: (c: string) => { cls.delete(c); } } };
  const tap = () => {
    if (cls.has("maplibregl-compact-show")) { open = true; cls.delete("maplibregl-compact-show"); } else { cls.add("maplibregl-compact-show"); open = false; }
    open = !open; // the browser's own part
  };
  const readable = () => open && cls.has("maplibregl-compact-show");
  shutCredits({ querySelector: () => el });
  assert.equal(readable(), false);
  tap(); assert.equal(readable(), true, "one tap");
  tap(); assert.equal(readable(), false);
  tap(); cls.delete("maplibregl-compact-show"); // a drag of the map shuts them
  tap(); assert.equal(readable(), true, "one tap again");
  shutCredits(null);
});
