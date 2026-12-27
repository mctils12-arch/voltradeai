// One lifecycle-status registry for energy assets on the /data map: oil and
// gas pipelines, offshore platforms and (next) wells. Map Master Prompt
// Part 4: "a pipeline, platform or well is drawn by its STATUS ... from the
// source's own status field through a documented decode table, never
// inferred. Unknown status is its own class."
//
// ONE SOURCE OF TRUTH: the map expressions, the Legend rows and the card
// words of every asset layer are built from the tables below.
//
// HOW STATUS IS DRAWN (stated once, used by every layer):
//   points (platforms, wells): symbol = what it is, COLOUR = status, from
//     the DESIGN.md theme tokens (ASSET_STATUS_TOKEN names the token);
//   lines (pipelines): COLOUR = commodity (8 classes, too many for dash or
//     width), status = DASH + OPACITY. Not-built lines (construction,
//     proposed) are dashed; approximate geometry (confidence "approximate")
//     is fine-dashed whatever its status.
//
// DECODE TABLES (source field -> class; anything not listed -> "unknown"):
//   Sodir phase (pipelines pplCurrentPhase, facilities phase):
//     IN SERVICE -> operating; INSTALLATION, FABRICATION -> construction;
//     FUTURE -> proposed; SHUT DOWN -> shut_in; DECOMMISSIONED, ABANDONED
//     IN PLACE, PARTLY REMOVED -> abandoned. (REMOVED / DISPOSAL COMPLETED
//     are left out of the layers by the builders.)
//   OpenStreetMap lifecycle tags: construction:* or construction=yes ->
//     construction; proposed:* or proposed=yes -> proposed; disused:* or
//     disused=yes -> shut_in; abandoned:* or abandoned=yes -> abandoned; no
//     lifecycle tag -> unknown (mapped as existing; service not tagged).
//   US EIA pipeline layers: no per-line status -> unknown.
//   BOEM platform register (no removal date): no producing / idle field ->
//     unknown.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/assetStatus.test.ts`.

import { tokenColor, type DesignColorToken } from "./designTokens.ts";

export type AssetStatus ="operating" | "construction" | "proposed" | "shut_in" | "abandoned" | "unknown";
export type AssetConfidence = "source" | "derived" | "approximate";

export const ASSET_STATUS_ORDER: readonly AssetStatus[] = ["operating", "construction", "proposed", "shut_in", "abandoned", "unknown"];

export const ASSET_STATUS_LABEL: Readonly<Record<AssetStatus, string>> = {
  operating: "Operating / in service",
  construction: "Under construction / being installed",
  proposed: "Proposed / planned",
  shut_in: "Shut in, disused or mothballed",
  abandoned: "Abandoned or decommissioned",
  unknown: "Status not stated by the source",
};

/** DESIGN.md "Canonical theme tokens": the token each status colour is. */
export const ASSET_STATUS_TOKEN: Readonly<Record<AssetStatus, DesignColorToken>> = {
  operating: "--accent-green",
  construction: "--accent",
  proposed: "--accent-purple",
  shut_in: "--accent-orange",
  abandoned: "--text-tertiary",
  unknown: "--text-secondary",
};
/** The token values (lib/designTokens.ts; MapLibre paint cannot read CSS variables). */
export const ASSET_STATUS_COLOR: Readonly<Record<AssetStatus, string>> = Object.fromEntries(
  ASSET_STATUS_ORDER.map((s) => [s, tokenColor(ASSET_STATUS_TOKEN[s])]),
) as Record<AssetStatus, string>;

/** Line dash per status, in line widths (MapLibre line-dasharray). Solid = [1, 0]. */
export const ASSET_STATUS_DASH: Readonly<Record<AssetStatus, number[]>> = {
  operating: [1, 0],
  construction: [4, 2],
  proposed: [2, 2],
  shut_in: [4, 1.5, 1, 1.5],
  abandoned: [0.6, 1.8],
  // not stated: near-solid with a short periodic break, so it never reads the same as an operating
  // line (lead's rule 2026-12-08: two classes in one layer differ by 3:1 contrast or by shape; on
  // lines colour is commodity, so the dash is the shape). Gaps are sub-pixel on thin low-zoom lines.
  unknown: [10, 0.8],
};
export const ASSET_STATUS_LINE_OPACITY: Readonly<Record<AssetStatus, number>> = {
  operating: 0.9,
  construction: 0.9,
  proposed: 0.75,
  shut_in: 0.6,
  abandoned: 0.45,
  unknown: 0.72,
};
/** Approximate geometry (contract confidence "approximate"): fine dash, whatever the status. */
export const APPROXIMATE_DASH: readonly number[] = [1, 1];

/** CSS border style for a Legend chip that shows a line's status (same table as the map). */
export const ASSET_STATUS_LEGEND_BORDER: Readonly<Record<AssetStatus, string>> = {
  operating: "solid",
  construction: "dashed",
  proposed: "dashed",
  shut_in: "dashed",
  abandoned: "dotted",
  unknown: "solid",
};

/** Legend swatch for a line status: an SVG data URL drawing the same dash the map draws (dash in line widths). */
export function dashSwatch(dash: readonly number[], color = "#cbd5e1", opacity = 1, width = 26, stroke = 2.5): string {
  const solid = dash.length === 2 && dash[1] === 0;
  const da = solid ? "" : ` stroke-dasharray="${dash.map((d) => +(d * stroke).toFixed(2)).join(" ")}"`;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="8"><line x1="0" y1="4" x2="${width}" y2="4" stroke="${color}" stroke-opacity="${opacity}" stroke-width="${stroke}"${da}/></svg>`;
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;
}

// ── status marks on POINT symbols (SYMBOLS NOT DOTS, lead's rule 2026-12-08) ──
// The token colours cannot all differ by 3:1 from each other (pairwise table in
// assetStatus.test.ts), so every status also carries its own small mark on the
// symbol: a status is told apart by shape as well as colour. "Not stated" carries
// no mark (it is most points, and a mark would claim something). The icon registry
// (lib/mapIcons.ts) draws "<kind icon>--<status>" for every point kind.
export type StatusMark = "none" | "disc" | "ring" | "triangle" | "plus" | "bar" | "cross";
export const STATUS_MARK: Readonly<Record<AssetStatus | "completed", StatusMark>> = {
  operating: "disc",
  completed: "ring",
  construction: "triangle",
  proposed: "plus",
  shut_in: "bar",
  abandoned: "cross",
  unknown: "none",
};
/** Icon name for a point kind icon carrying a status mark. */
export function statusIconName(kindIcon: string, status: string): string {
  return `${kindIcon}--${status}`;
}
/** Expression: "<kind icon expression>--<status>", a status outside the given order drawn as "unknown". */
export function statusIconExpression(kindIconExpr: unknown[], order: readonly string[], prop = "status"): unknown[] {
  return ["concat", kindIconExpr, "--", ["match", ["get", prop], [...order.filter((s) => s !== "unknown")], ["get", prop], "unknown"]];
}

export function isAssetStatus(v: unknown): v is AssetStatus {
  return typeof v === "string" && (ASSET_STATUS_ORDER as readonly string[]).includes(v);
}

/** Sodir phase text (any case) -> class; null when the phase is not in the table. */
export const SODIR_PHASE_STATUS: Readonly<Record<string, AssetStatus>> = {
  "IN SERVICE": "operating",
  INSTALLATION: "construction",
  FABRICATION: "construction",
  FUTURE: "proposed",
  "SHUT DOWN": "shut_in",
  DECOMMISSIONED: "abandoned",
  "ABANDONED IN PLACE": "abandoned",
  "PARTLY REMOVED": "abandoned",
};
export function sodirPhaseStatus(phase: unknown): AssetStatus {
  const k = typeof phase === "string" ? phase.trim().toUpperCase() : "";
  return SODIR_PHASE_STATUS[k] ?? "unknown";
}

/** MapLibre expression: Sodir phase property (title case in the files) -> class. */
export function sodirPhaseExpression(prop: string): unknown[] {
  return ["match", ["upcase", ["to-string", ["coalesce", ["get", prop], ""]]],
    ...Object.entries(SODIR_PHASE_STATUS).flatMap(([k, v]) => [k, v]), "unknown"];
}

/** Expression: a status class -> a value from a per-status table. */
export function statusMatch<T>(classExpr: unknown, table: Readonly<Record<AssetStatus, T>>, wrap: (v: T) => unknown = (v) => v): unknown[] {
  return ["match", classExpr, ...ASSET_STATUS_ORDER.filter((s) => s !== "unknown").flatMap((s) => [s, wrap(table[s])]), wrap(table.unknown)];
}

// ── wells: one more class (lead's ruling 2026-12-08) ─────────────────────────
// A well register's "completed" (BOEM COM, NSTA Constructed) says the well was drilled
// and finished, not that it produces. It is its own class, `completed`; `operating` is
// used for a well only where the register itself states production or injection
// (Sodir PRODUCING / INJECTING / ONLINE/OPERATIONAL). Pipelines and platforms keep the six.
export type WellStatus = AssetStatus | "completed";
export const WELL_STATUS_ORDER: readonly WellStatus[] = ["operating", "completed", "construction", "proposed", "shut_in", "abandoned", "unknown"];
export const WELL_STATUS_TOKEN: Readonly<Record<WellStatus, DesignColorToken>> = { ...ASSET_STATUS_TOKEN, completed: "--accent-bright" };
export const WELL_STATUS_COLOR: Readonly<Record<WellStatus, string>> = Object.fromEntries(
  WELL_STATUS_ORDER.map((s) => [s, tokenColor(WELL_STATUS_TOKEN[s])]),
) as Record<WellStatus, string>;
export const WELL_STATUS_LABEL: Readonly<Record<WellStatus, string>> = {
  ...ASSET_STATUS_LABEL,
  operating: "Producing or injecting (as the register states)",
  completed: "Completed (the register does not say whether it is producing)",
};
export function isWellStatus(v: unknown): v is WellStatus {
  return typeof v === "string" && (WELL_STATUS_ORDER as readonly string[]).includes(v);
}

/** Card line: "Since 2019" style suffix from a source date, or "". */
export function sinceWords(date: unknown): string {
  const y = typeof date === "string" || typeof date === "number" ? String(date).match(/^(\d{4})/)?.[1] : undefined;
  return y ? `, since ${y}` : "";
}
