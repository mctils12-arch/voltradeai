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
  unknown: [1, 0],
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

/** Card line: "Since 2019" style suffix from a source date, or "". */
export function sinceWords(date: unknown): string {
  const y = typeof date === "string" || typeof date === "number" ? String(date).match(/^(\d{4})/)?.[1] : undefined;
  return y ? `, since ${y}` : "";
}
