// LINE PICK — "click a line and it tells you what it is" (human 2026-12-10:
// "i want to see what these lines are so with power lines or these you click
// on it and it tell you what it is").
//
// Two gaps this closes, both generic so a new line layer is covered the day
// it ships:
//
//   1. HIT TOLERANCE. MapLibre's layer-scoped click only fires when the
//      cursor lands on the painted pixels. A 0.8–1.6px line is a target
//      nobody hits on a phone (and rarely with a mouse), so layers that DO
//      have cards (cables, pipelines, HIFLD lines, airspace) read as dead.
//      An unclaimed click is retried as a small box query, growing until it
//      finds a line, and handed to the SAME handler an exact hit reaches
//      (mapInteractions' click-target registry) — one card per layer.
//   2. LINES WITH NO CARD AT ALL. The OSM power grid (every continent),
//      country and state borders and the time-zone lines drew with nothing
//      behind them. describeLine() gives each a real card from the feature's
//      own catalogued fields; any other line gets its name and its layer in
//      plain words, never the source's raw field names.
//
// Honesty: every value shown is a field the source carries (OSM tags,
// Natural Earth names) or a lookup with a named source (time zones: the
// tz-lookup boundary data + the browser's IANA database, evaluated NOW).
// Nothing is inferred beyond that — an untagged voltage reads "untagged",
// never a guess.

import { offsetMinAt, sideLabel, zoneOf } from "./air/tzCrossings";
import { plainDate, titleCaseName } from "./cardText";

export interface LinePickFeature {
  layer?: { id?: string; type?: string };
  properties?: Record<string, unknown> | null;
  geometry?: { type?: string; coordinates?: unknown };
}

/** Structural slice of maplibregl.Map this needs (unit-testable fake). */
export interface LinePickMap {
  queryRenderedFeatures(geometry: [[number, number], [number, number]], options?: { layers?: string[] }): LinePickFeature[];
  getStyle(): { layers?: Array<{ id: string; type: string }> } | undefined;
}

/** box half-sizes tried in order, smallest first (px); coarse pointers reach further */
export const PICK_RADII_FINE = [3, 6, 10] as const;
export const PICK_RADII_COARSE = [6, 12, 18] as const;

/** line layers that are never a pick target (they belong to an open card) */
const NEVER_PICK = new Set(["trail-line"]);
/** and lines that belong to something else that has the card: a line's own halo, a road's one-way arrows, an Argo
 *  float's track, an approach procedure, the Time Machine's own drawings */
const PART_OF_ANOTHER = /^(vt-proc-|replay-(straits|tfr)-|argo-track-|roads-oneway$)|-halo$/;
export const isNotAPick = (id: string): boolean => NEVER_PICK.has(id) || PART_OF_ANOTHER.test(id);

/** the rendered line layers on the map right now */
export function lineLayerIds(map: LinePickMap): string[] {
  const layers = map.getStyle()?.layers || [];
  // the tap-to-trace highlight (lib/lineTrace.ts, "vt-trace-*") is a selection, not a line: a tap on it picks the line beneath
  return layers.filter((l) => l.type === "line" && !isNotAPick(l.id) && !l.id.startsWith("vt-trace")).map((l) => l.id);
}

/**
 * The line features nearest a click: the smallest box radius that hits any
 * line wins, and within it the topmost layer wins (queryRenderedFeatures
 * returns top-down). Every feature of THAT layer inside the box comes back —
 * a shared border is two country polygons, and the card names both.
 */
export function pickLine(map: LinePickMap, point: { x: number; y: number }, radii: readonly number[]): { layerId: string; features: LinePickFeature[] } | null {
  const layers = lineLayerIds(map);
  if (!layers.length) return null;
  for (const r of radii) {
    let hits: LinePickFeature[] = [];
    try {
      hits = map.queryRenderedFeatures([[point.x - r, point.y - r], [point.x + r, point.y + r]], { layers }) || [];
    } catch { return null; } // style mid-swap
    const top = hits.find((f) => f.layer?.id);
    if (top?.layer?.id) {
      const id = top.layer.id;
      return { layerId: id, features: hits.filter((f) => f.layer?.id === id) };
    }
  }
  return null;
}

/**
 * Layer ids whose registered click handler should answer a near-miss on
 * `id`: the layer itself, then its sibling for outline/casing strokes that
 * only outline a fill or a point layer which owns the card.
 */
export function clickTargetCandidates(id: string): string[] {
  const out = [id];
  const m = /^(.*)-(outline|line|casing|streaks|area-line)$/.exec(id);
  if (m) for (const s of ["-fill", "-pt", "-pts", "-sym", "-area-fill", ""]) out.push(m[1] + s);
  return out;
}

// ── describers ────────────────────────────────────────────────────────────

export interface LineCard {
  kind: "transmission" | "boundary" | "timezone" | "line";
  title: string;
  subtitle: string;
  stats?: Array<{ label: string; value: string }>;
  facts?: Array<{ label: string; value: string }>;
  sourceTag?: string;
  body: string;
}

const str = (v: unknown): string | null => {
  if (v == null) return null;
  const s = String(v).trim();
  return s && s !== "null" && s !== "undefined" ? s : null;
};

/** OSM voltage tag ("380000;220000", "138000", "400 kV") → "380 / 220 kV", or null */
export function formatOsmVoltage(v: unknown): string | null {
  const s = str(v);
  if (!s) return null;
  const parts = s.split(/[;,]/).map((p) => p.trim()).filter(Boolean);
  const kv = parts.map((p) => {
    const n = Number(p.replace(/\s*k?v$/i, ""));
    if (!Number.isFinite(n) || n <= 0) return null;
    // OSM's convention is volts; only an explicit "kV" suffix is kV
    const k = /kv$/i.test(p) ? n : n / 1000;
    return Number.isInteger(k) ? String(k) : String(Number(k.toFixed(2)));
  }).filter((x): x is string => x != null);
  if (!kv.length) return null;
  return `${Array.from(new Set(kv)).join(" / ")} kV`;
}

const OSM_POWER_TITLE: Record<string, string> = {
  line: "Power line",
  minor_line: "Distribution line",
  cable: "Power cable",
};

function osmPowerCard(p: Record<string, unknown>, tier: string): LineCard {
  const power = str(p.power) || "line";
  const loc = str(p.location);
  let title = OSM_POWER_TITLE[power] || "Power line";
  if (power === "cable") title = loc === "underwater" || loc === "submarine" ? "Submarine power cable" : loc === "underground" ? "Underground power cable" : "Power cable";
  const volts = formatOsmVoltage(p.voltage);
  const name = str(p.name) || str(p.ref);
  const operator = str(p.operator);
  const tierLabel: Record<string, string> = { hv: "transmission (≥230 kV)", mv: "sub-transmission (100–230 kV)", low: "distribution (<100 kV)", unknown: "voltage untagged" };
  const facts: Array<{ label: string; value: string }> = [];
  const add = (label: string, v: unknown) => { const s = str(v); if (s) facts.push({ label, value: s }); };
  add("Name", p.name); add("Ref", p.ref); add("Operator", p.operator); add("Owner", p.owner);
  add("Frequency", p.frequency ? `${p.frequency} Hz` : null); add("Location", p.location);
  add("Line type", p.line); add("Wires", p.wires); add("Start date", p.start_date);
  return {
    kind: "transmission",
    title,
    subtitle: [volts || "voltage untagged", name, operator].filter(Boolean).join(" · "),
    stats: [
      { label: "Voltage", value: volts || "—" },
      { label: "Circuits", value: str(p.circuits) || "—" },
      { label: "Cables", value: str(p.cables) || "—" },
      { label: "Class", value: (tierLabel[tier] || "—").split(" ")[0] },
    ],
    facts,
    sourceTag: "OSM",
    body: `Drawn in the ${tierLabel[tier] || "grid"} class.\n` +
      "Fields are OpenStreetMap tags exactly as mapped — a blank field is untagged in OSM, not zero.\n\n" +
      "© OpenStreetMap contributors, ODbL (community grid mapping).",
  };
}

export interface TzSide { zone: string; label: string; offsetMin: number; localTime: string }

/**
 * The distinct clocks around a time-zone line: sample points on both sides
 * of the click, look each up (tz-lookup) and read its offset NOW from the
 * browser's IANA database. Ordered west → east by sample longitude.
 */
export function tzSidesAt(samples: Array<{ lng: number; lat: number }>, nowMs = Date.now()): TzSide[] {
  const tSec = Math.floor(nowMs / 1000);
  const seen = new Map<string, TzSide & { lng: number }>();
  for (const s of samples) {
    const zone = zoneOf(s.lat, s.lng);
    if (!zone) continue;
    const off = offsetMinAt(zone, tSec);
    if (off == null) continue;
    const key = `${off}`; // one row per CLOCK: two zones on the same offset read as one side
    if (seen.has(key)) continue;
    let localTime = "";
    try {
      localTime = new Intl.DateTimeFormat("en-US", { timeZone: zone, hour: "numeric", minute: "2-digit" }).format(new Date(nowMs));
    } catch { localTime = ""; } // zone unknown to this browser: the offset still reads
    seen.set(key, { zone, label: sideLabel(zone, tSec, off), offsetMin: off, localTime, lng: s.lng });
  }
  return Array.from(seen.values()).sort((a, b) => a.lng - b.lng).map(({ lng: _l, ...rest }) => rest);
}

function offsetText(min: number): string {
  if (min === 0) return "UTC";
  const a = Math.abs(min);
  return `UTC${min < 0 ? "−" : "+"}${Math.floor(a / 60)}${a % 60 ? ":" + String(a % 60).padStart(2, "0") : ""}`;
}

function tzCard(kind: "border" | "dateline", sides: TzSide[]): LineCard {
  const title = kind === "dateline" ? "Date line / nautical zone line" : "Time zone border";
  const subtitle = sides.length >= 2
    ? sides.map((s) => s.label).join(" | ")
    : sides.length === 1 ? `${sides[0].label} on both sides here` : "clocks differ across this line";
  const stats = sides.slice(0, 4).map((s) => ({ label: s.label, value: s.localTime || offsetText(s.offsetMin) }));
  const facts = sides.map((s) => ({ label: s.label, value: `${offsetText(s.offsetMin)} · ${s.zone}` }));
  return {
    kind: "timezone",
    title,
    subtitle,
    stats: stats.length ? stats : undefined,
    facts,
    sourceTag: "IANA tz",
    body: (kind === "dateline"
      ? "The International Date Line, or a meridian between the nautical time zones ships keep at sea.\n"
      : "A border between land time zones whose clocks differ today.\n") +
      "Local times are now, each side's own clock (daylight saving applied).\n\n" +
      "Line: timezone-boundary-builder, simplified for display (ODbL) — approximate near borders. " +
      "Zones: tz-lookup (CC0) + your browser's IANA time zone database.",
  };
}

function boundaryCard(layerId: string, features: LinePickFeature[]): LineCard {
  if (layerId === "ne-admin1") {
    const countries = Array.from(new Set(features.map((f) => str(f.properties?.adm0)).filter((x): x is string => !!x)));
    return {
      kind: "boundary",
      title: "State / province boundary",
      subtitle: countries.length ? `Inside ${countries.join(", ")}` : "First-level subdivision",
      sourceTag: "Natural Earth",
      body: "A first-level internal boundary (state, province, region).\n\n" +
        "Natural Earth 1:50m, public domain — generalized reference line, not survey-grade.",
    };
  }
  const names = Array.from(new Set(features.map((f) => str(f.properties?.name)).filter((x): x is string => !!x)));
  return {
    kind: "boundary",
    title: names.length >= 2 ? "International border" : "Country border",
    subtitle: names.length ? names.join(" — ") : "Country outline",
    facts: features
      .filter((f) => str(f.properties?.name))
      .map((f) => ({ label: str(f.properties?.name)!, value: str(f.properties?.iso3) || "—" })),
    sourceTag: "Natural Earth",
    body: "A national boundary (or coastline where a country meets the sea).\n\n" +
      "Natural Earth 1:110m, public domain — generalized reference line, not survey-grade.",
  };
}

/** "coalmine-outline" → "Coalmine outline" */
export function humanizeLayerId(id: string): string {
  const s = id.replace(/^vt-/, "").replace(/[_-]+/g, " ").trim();
  return s ? s[0].toUpperCase() + s.slice(1) : "Map line";
}

/** What each remaining line is, in words: lines that only mark an edge or an estimate, so no layer card fits them. */
const EDGE_CARDS: ReadonlyArray<[RegExp, (p: Record<string, unknown>) => Omit<LineCard, "kind">]> = [
  [/^portdwell-anchorage-line$/, (p) => ({
    title: titleCaseName(str(p.name)) || "Charted anchorage", subtitle: "Charted anchorage area",
    facts: str(p.source_date) ? [{ label: "Chart date", value: chartDate(p.source_date) }] : [],
    sourceTag: "NOAA",
    body: "An area NOAA's nautical charts mark for ships to anchor in. Ships stopped inside it count as waiting at anchor on the port's card.\n\nNot for navigation.",
  })],
  [/^nuke-ring-/, (p) => ({
    title: "Estimated blast ring", subtitle: [str(p.y) ? `Nuclear test, ${str(p.y)}` : "Nuclear test", Number(p.kt) > 0 ? `${Number(p.kt).toLocaleString("en-US")} kilotons` : null].filter(Boolean).join(" · "),
    facts: [],
    body: "How far severe blast damage (5 psi) would have reached, estimated from the test's catalogued yield. An estimate, not a measurement, and it says nothing about fallout. Tap the symbol in the middle for the test.",
  })],
  [/^lightning-fov-/, (p) => ({
    title: `Edge of ${({ 19: "GOES-19 (GOES-East)", 18: "GOES-18 (GOES-West)" } as Record<number, string>)[Number(p.sat)] ?? "the satellite"}'s lightning view`, subtitle: "Lightning coverage",
    facts: [], sourceTag: "NOAA GLM",
    body: "The satellite's lightning mapper sees inside this box. Outside it nothing is observed, so an empty map there does not mean no lightning.",
  })],
  [/^seafloor-confidence-.*-extent$/, (p) => ({
    title: "Edge of the sea floor survey data", subtitle: str(p.region) ? titleCaseName(str(p.region)!.toUpperCase()) : "Sea floor confidence",
    facts: [], sourceTag: "GEBCO",
    body: "How each part of the sea floor was measured is shown inside this box only. Outside it we hold no data for this layer.",
  })],
];
/** NOAA writes a chart's source date as "20230801" or "2023-08"; anything else as written. */
const chartDate = (v: unknown): string => plainDate(String(v).replace(/^(\d{4})(\d{2})(\d{2})$/, "$1-$2-$3"));

function edgeOrPlainCard(layerId: string, p: Record<string, unknown>, layerName?: string): LineCard {
  const edge = EDGE_CARDS.find(([re]) => re.test(layerId))?.[1](p);
  if (edge) return { kind: "line", ...edge };
  // a line nobody wrote a card for: its name and its layer, never the source's field names
  const name = str(p.name) || str(p.title) || str(p.label), layer = layerName || humanizeLayerId(layerId);
  return { kind: "line", title: name || layer, subtitle: name ? layer : "Map line", facts: [], body: "The source gives no further description of this line." };
}

/**
 * The card for a picked line that has no handler of its own. `tzSides` is
 * required for the time-zone layers (the caller samples around the click).
 */
export function describeLine(layerId: string, features: LinePickFeature[], ctx: { tzSides?: TzSide[]; layerName?: string } = {}): LineCard | null {
  const f = features[0];
  if (!f) return null;
  const p = (f.properties || {}) as Record<string, unknown>;
  const grid = /^powergrid_.+-(hv|mv|low|unknown)$/.exec(layerId);
  if (grid) return osmPowerCard(p, grid[1]);
  if (layerId === "tz-borders") return tzCard("border", ctx.tzSides || []);
  if (layerId === "tz-dateline") return tzCard("dateline", ctx.tzSides || []);
  if (layerId === "ne-boundaries" || layerId === "ne-admin1") return boundaryCard(layerId, features);
  return edgeOrPlainCard(layerId, p, ctx.layerName);
}
