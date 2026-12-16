/**
 * heightBands.ts — the height bands every /data layer sits in (Map Master
 * Prompt Part 19, "Altitude-stacked layers", 2026-12-15).
 *
 * ONE SCHEME: this extends the registry's existing `altitudeRef` (what z
 * means for a layer) with a `band` block (where the layer's data really
 * lives, top to bottom). It is not a second scheme: `altitudeRef` says how
 * to read a height, `band` says which height. server/layersRegistry.test.ts
 * holds the two together (bandAgreesWithAltitudeRef below).
 *
 * A layer's registry entry carries
 *   "band": {"id": <HeightBandId>, "floorM": n|null, "ceilM": n|null,
 *            "basis": <HeightBasis>, "note"?: string}
 * floorM / ceilM are metres relative to mean sea level (negative = below);
 * "surface" means on the ground or sea surface, whatever its elevation, so
 * it is 0..0 by convention. The pair is the LAYER's envelope and must sit
 * inside its band's limits. Non-height bands (sky, unplaced) carry null.
 *
 * Shared by the server (registry ratchet) and the client (typed LayerMeta,
 * future legend grouping by band). No imports: pure data + checks.
 */

export type HeightBandId =
  | "sky"
  | "orbit"
  | "ionosphere"
  | "upper_atmosphere"
  | "flight_levels"
  | "low_airspace"
  | "surface"
  | "underground"
  | "unplaced";

/**
 * How the layer knows its height.
 *  measured   — an instrument reports it per feature (aircraft barometric
 *               altitude, a sounding) or the feature lies on the measured
 *               terrain / sea surface;
 *  modelled   — a physical model places it (auroral emission height, NWP
 *               output level, gravity-predicted bathymetry, ephemeris);
 *  propagated — an orbit propagator places it (SGP4 from element sets);
 *  declared   — an authority publishes the floor and ceiling (a TFR);
 *  nominal    — the band follows from what the thing is (a pipeline is
 *               buried, a cable lies on the seabed) but our data holds no
 *               per-feature height, so it is drawn at the surface for now;
 *  none       — the layer has no map geometry (a tabular panel list).
 */
export type HeightBasis = "measured" | "modelled" | "propagated" | "declared" | "nominal" | "none";

export interface HeightBandDef {
  id: HeightBandId;
  label: string;
  /** band limits in metres MSL; null = unbounded on that side (or no height) */
  floorM: number | null;
  ceilM: number | null;
  /** one line for the legend / card */
  blurb: string;
}

/** Top to bottom: the order the legend groups layers in. */
export const HEIGHT_BANDS: readonly HeightBandDef[] = [
  { id: "sky", label: "Sky (celestial sphere)", floorM: null, ceilM: null,
    blurb: "drawn on the sky sphere at infinity, not at a height above Earth" },
  { id: "orbit", label: "Orbit", floorM: 160_000, ceilM: null,
    blurb: "160 km to beyond 36,000 km, propagated positions (SGP4)" },
  { id: "ionosphere", label: "Ionosphere", floorM: 80_000, ceilM: 1_000_000,
    blurb: "about 80 to 1,000 km, a modelled band" },
  { id: "upper_atmosphere", label: "Upper atmosphere", floorM: 13_700, ceilM: 80_000,
    blurb: "above the flight levels and below the ionosphere (bolide bursts)" },
  { id: "flight_levels", label: "Flight levels", floorM: 3_048, ceilM: 13_700,
    blurb: "3,048 to 13,700 m (FL100 to FL450)" },
  { id: "low_airspace", label: "Low airspace", floorM: 0, ceilM: 3_048,
    blurb: "0 to 3,048 m (10,000 ft)" },
  { id: "surface", label: "Surface", floorM: 0, ceilM: 0,
    blurb: "on the ground or the sea surface" },
  { id: "underground", label: "Underground and seafloor", floorM: -11_000, ceilM: 0,
    blurb: "below the surface: seafloor, seabed cables, buried pipelines" },
  { id: "unplaced", label: "Not on the map", floorM: null, ceilM: null,
    blurb: "tabular layers with no map geometry (panel lists)" },
] as const;

export const HEIGHT_BAND_IDS: ReadonlySet<string> = new Set(HEIGHT_BANDS.map((b) => b.id));
export const HEIGHT_BASES: ReadonlySet<string> = new Set(["measured", "modelled", "propagated", "declared", "nominal", "none"]);
/** bands with no height: floorM / ceilM must be null */
const NON_HEIGHT: ReadonlySet<string> = new Set(["sky", "unplaced"]);

export interface LayerBand {
  id: HeightBandId;
  floorM: number | null;
  ceilM: number | null;
  basis: HeightBasis;
  note?: string;
}

export function heightBandDef(id: string): HeightBandDef | undefined {
  return HEIGHT_BANDS.find((b) => b.id === id);
}

/** Why a layer's band block is malformed, or null when it is well formed. */
export function bandProblem(b: unknown): string | null {
  if (!b || typeof b !== "object" || Array.isArray(b)) return "band must be an object";
  const o = b as Record<string, unknown>;
  if (typeof o.id !== "string" || !HEIGHT_BAND_IDS.has(o.id)) return `band.id must be one of ${[...HEIGHT_BAND_IDS].join("|")}`;
  if (typeof o.basis !== "string" || !HEIGHT_BASES.has(o.basis)) return `band.basis must be one of ${[...HEIGHT_BASES].join("|")}`;
  if ("note" in o && (typeof o.note !== "string" || o.note.length < 5)) return "band.note, when present, must be a sentence";
  const def = heightBandDef(o.id)!;
  if (NON_HEIGHT.has(o.id)) {
    if (o.floorM !== null || o.ceilM !== null) return `band ${o.id} has no height: floorM and ceilM must be null`;
    if (o.id === "unplaced" && o.basis !== "none") return "an unplaced layer's basis is none";
    return null;
  }
  if (o.basis === "none") return "basis none is only for unplaced layers";
  if (typeof o.floorM !== "number" || !Number.isFinite(o.floorM)) return "band.floorM must be a finite number of metres";
  if (typeof o.ceilM !== "number" || !Number.isFinite(o.ceilM)) return "band.ceilM must be a finite number of metres";
  if (o.floorM > o.ceilM) return "band.floorM must be <= band.ceilM";
  // the layer's envelope must touch its band (a layer may span upward into
  // the next band — aircraft run from the ground through the flight levels —
  // but its declared band must be where it lives)
  if (def.ceilM !== null && o.floorM > def.ceilM) return `band.floorM ${o.floorM} is above the ${o.id} band (ceiling ${def.ceilM} m)`;
  if (def.floorM !== null && o.ceilM < def.floorM) return `band.ceilM ${o.ceilM} is below the ${o.id} band (floor ${def.floorM} m)`;
  if (o.id === "surface" && (o.floorM !== 0 || o.ceilM !== 0)) return "a surface band is 0..0 by convention";
  if (o.id === "underground" && o.ceilM > 0) return "an underground band's ceiling is at most 0";
  return null;
}

/**
 * The two schemes must agree: altitudeRef says what z means, band says which
 * height. A surface-referenced layer may declare the underground band only
 * as `nominal` (it lies below the surface by nature but carries no depth, so
 * it is still drawn on the surface).
 */
export function bandAgreesWithAltitudeRef(altitudeRef: string | undefined, b: LayerBand): boolean {
  switch (altitudeRef) {
    case undefined: return true;
    case "depth":
    case "underground": return b.id === "underground";
    case "orbit": return b.id === "orbit";
    case "msl":
    case "agl": return b.id === "low_airspace" || b.id === "flight_levels" || b.id === "upper_atmosphere";
    case "surface": return b.id === "surface" || (b.id === "underground" && b.basis === "nominal");
    default: return false;
  }
}
