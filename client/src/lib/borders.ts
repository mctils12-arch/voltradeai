// Country borders, coastlines and state / province lines (RAW reference
// geography; no predictive claim).
//
// Data: client/public/tiles/borders_country.pmtiles (source-layer "borders")
// and borders_admin1.pmtiles (source-layer "admin1"), built by
// scripts/borders_build.py from Overture Maps (OpenStreetMap, ODbL 1.0).
//
// WHY TILES (owner 2026-12-27: "it does not follow the country or state
// exactly"): the two layers drew one whole-world file each, coarse enough to
// download at once (Natural Earth 1:110m and 1:50m), so at z6 a border was one
// straight stroke across 100+ km of coast. Detail and speed only go together
// when the map reads the tiles on screen, thinned to half a pixel for each
// zoom (0.6 and 0.75 at z2 and z3, so the whole-Earth view stays about as light as
// it was). Every line is a subset of the source's own points; nothing is smoothed
// or curved, so a border that is straight on the ground stays straight.
//
// The two layers stay two files, so a visitor with only country borders on
// never downloads the state lines.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/borders.test.ts`.

export const BORDERS_META = "borders.meta.json";
export const BORDERS_COUNTRY_TILES = "borders_country.pmtiles";
export const BORDERS_ADMIN1_TILES = "borders_admin1.pmtiles";

export const BORDER_LINE_ID = "borders-country";
export const BORDER_DISPUTED_ID = "borders-disputed";
export const BORDER_STATE_ID = "borders-state";
export const BORDER_ATTRIBUTION = "© OpenStreetMap contributors";

export type BorderSet = "country" | "admin1";

const SETS: Record<BorderSet, { source: string; layers: readonly string[] }> = {
  country: { source: "borders-country-src", layers: [BORDER_LINE_ID, BORDER_DISPUTED_ID] },
  admin1: { source: "borders-admin1-src", layers: [BORDER_STATE_ID] },
};

/** the one border colour, on the map and in the legend */
export const borderColor = (alpha = 1): string => `rgba(179,194,216,${alpha})`;

/** the dash a disputed border is drawn with (line-width units) */
export const DISPUTED_DASH: readonly number[] = [3, 2];

/**
 * Style layers, bottom to top. Colours and widths are the ones these layers always had; only the shapes changed.
 * SPEED: borders and coast share ONE layer (the coast's thinner width comes from the line's own kind), and the
 * joins and caps stay the plain ones: rounding every bend of a detailed coast multiplies its triangles, and at
 * under 2 px wide nobody can see it.
 */
export function borderLayerDefs(set: BorderSet): Array<Record<string, unknown> & { id: string }> {
  const source = SETS[set].source;
  if (set === "admin1") {
    return [{
      id: BORDER_STATE_ID, type: "line", source, "source-layer": "admin1", minzoom: 2,
      paint: {
        // dimmer and thinner than country borders, fading in over zoom 2 to 4
        "line-color": borderColor(0.38),
        "line-width": ["interpolate", ["linear"], ["zoom"], 3, 0.5, 8, 1.1],
        "line-opacity": ["interpolate", ["linear"], ["zoom"], 2, 0, 3, 0.55, 4, 1],
      },
    }];
  }
  const base = { type: "line", source, "source-layer": "borders" };
  // the coast now follows every inlet, so it is drawn a little thinner than a border between two countries
  const kind = (border: number, coast: number) => ["match", ["get", "k"], "c", coast, border];
  return [
    { id: BORDER_LINE_ID, ...base, filter: ["!", ["has", "dis"]],
      paint: { "line-color": borderColor(0.55), "line-width": ["interpolate", ["linear"], ["zoom"], 2, kind(0.7, 0.5), 8, kind(1.6, 1.2)] } },
    { id: BORDER_DISPUTED_ID, ...base, filter: ["has", "dis"],
      paint: { "line-color": borderColor(0.75), "line-width": ["interpolate", ["linear"], ["zoom"], 2, 0.7, 8, 1.6], "line-dasharray": [...DISPUTED_DASH] } },
  ];
}

export interface BorderMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
  getStyle(): { layers?: Array<{ id: string; type: string }> } | undefined;
}

// ── Law IV (RENDERING & MOTION LAW): declared cap, VRAM budget, teardown ─────
/** Border + state lines in the source (the build writes the counts to borders.meta.json). */
export const maxFeatures = 100_000;
/** VRAM budget in MB: line buckets of the tiles in view; MapLibre's tile cache holds the tiles. */
export const vramBudget = 24;
const attached = new Map<BorderSet, BorderMap>();

/** `tileUrl` is the page's absolute URL for the file (datamap.tsx tilePath()). Under every other line, icon and label. */
export function addBorders(map: BorderMap, set: BorderSet, tileUrl: string): void {
  attached.set(set, map);
  const { source } = SETS[set];
  if (!map.getSource(source)) map.addSource(source, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: BORDER_ATTRIBUTION });
  const own = new Set(Object.values(SETS).flatMap((s) => s.layers));
  // state lines go under the country lines when both are on, whichever was switched on first
  const under = (map.getStyle()?.layers || []).find((l) => ["symbol", "circle", "line"].includes(l.type) && (set === "admin1" || !own.has(l.id)))?.id;
  for (const def of borderLayerDefs(set)) if (!map.getLayer(def.id)) map.addLayer(def, under);
}

/** Teardown on toggle-off: removes this set's style layers and source. Idempotent. */
export function disposeBorders(set: BorderSet): void {
  const map = attached.get(set);
  attached.delete(set);
  // no style = the map is being torn down or swapped, and the layers went with it
  if (!map?.getStyle()) return;
  for (const id of SETS[set].layers) if (map.getLayer(id)) map.removeLayer(id);
  if (map.getSource(SETS[set].source)) map.removeSource(SETS[set].source);
}

export function dispose(): void {
  for (const set of ["country", "admin1"] as const) disposeBorders(set);
}

export interface BordersMeta {
  release?: string;
  border_lines?: number;
  disputed_lines?: number;
  state_lines?: number;
  state_countries?: number;
}

/** the status line under the toggle */
export function borderStatusNote(set: BorderSet, meta: BordersMeta | null | undefined): string {
  const src = "OpenStreetMap via Overture Maps (ODbL)";
  return set === "country"
    ? `borders and coastlines, ${src}. Dashed = disputed. Reference, not survey-grade`
    : `first-level subdivisions${meta?.state_countries ? ` in ${meta.state_countries} countries and territories` : ""}, ${src}. Small ones appear as you zoom in. Reference, not survey-grade`;
}

// ── click card ───────────────────────────────────────────────────────────────

const BORDER_IDS: ReadonlySet<string> = new Set(Object.values(SETS).flatMap((s) => s.layers));
export function isBorderLayer(layerId: string): boolean {
  return BORDER_IDS.has(layerId);
}

type Props = Record<string, unknown>;
const text = (v: unknown): string | null => {
  const s = v == null ? "" : String(v).trim();
  return s || null;
};

export interface BorderCard {
  kind: "boundary";
  title: string;
  subtitle: string;
  facts?: Array<{ label: string; value: string }>;
  sourceTag: string;
  body: string;
}

const SOURCE_WORDS = "OpenStreetMap via Overture Maps (ODbL). A reference line, not survey-grade.";

/** Every value is a field the line carries; a side the source does not name is left out, never guessed. */
export function borderCard(layerId: string, features: ReadonlyArray<{ properties?: Props | null }>): BorderCard {
  const props = features.map((f) => f.properties || {});
  if (layerId === BORDER_STATE_ID) {
    const countries = Array.from(new Set(props.map((p) => text(p.adm0)).filter((x): x is string => !!x)));
    return {
      kind: "boundary", title: "State / province boundary", sourceTag: "OpenStreetMap",
      subtitle: countries.length ? `Inside ${countries.join(", ")}` : "First-level subdivision",
      body: `A first-level internal boundary (state, province, region).\n\n${SOURCE_WORDS}`,
    };
  }
  // a border next to a coast wins the tap: it says more
  const borders = props.filter((p) => p.k !== "c");
  const coastOnly = borders.length === 0 && props.length > 0;
  const sides = new Map<string, string>();
  for (const p of coastOnly ? props : borders) {
    for (const [n, c] of [["a", "ca"], ["b", "cb"]] as const) {
      const name = text(p[n]);
      if (name && !sides.has(name)) sides.set(name, text(p[c]) || "—");
    }
  }
  const names = Array.from(sides.keys());
  const facts = names.map((n) => ({ label: n, value: sides.get(n)! }));
  if (coastOnly) {
    return {
      kind: "boundary", title: "Coastline", subtitle: names.length ? names.join(" · ") : "Country not named in the source",
      facts, sourceTag: "OpenStreetMap",
      body: `Where the land meets the sea (the high-water line, as mapped).\n\n${SOURCE_WORDS}`,
    };
  }
  const disputed = layerId === BORDER_DISPUTED_ID;
  return {
    kind: "boundary",
    title: disputed ? "Disputed border" : names.length >= 2 ? "International border" : "Country border",
    subtitle: names.length ? names.join(" — ") : disputed ? "The source marks this line as disputed" : "Country border",
    facts, sourceTag: "OpenStreetMap",
    body: (disputed
      ? "The source marks this line as disputed. Where two sides claim different lines, both are drawn; the map takes no side.\n\n"
      : "A border between two countries on land.\n\n") + SOURCE_WORDS,
  };
}
