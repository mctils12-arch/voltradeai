// In service, out of service, being built, or not stated: the one colour scale
// the submarine cable and pipeline layers share when the map is told to colour
// lines by service (Mike, 2026-12-08: "operational vs non-operational shown in
// different colors"). Each layer keeps its own "Type" colours; the switch in
// the layers panel picks which of the two the lines use.
//
// A line is "in" or "out" only when a source says so. Nothing is inferred from
// a line merely being on a map, from its age, or from a planned date passing.
//
// Hermetic: `npx tsx --test client/src/lib/serviceState.test.ts`.

import { tokenColor } from "./designTokens.ts";
import { dashSwatch } from "./assetStatus.ts";

export type ServiceState = "in" | "out" | "planned" | "unstated";
export const SERVICE_ORDER: readonly ServiceState[] = ["in", "out", "planned", "unstated"];

export const SERVICE_LABEL: Readonly<Record<ServiceState, string>> = {
  in: "In service",
  out: "Out of service (disused, idle, retired or withdrawn)",
  planned: "Planned or being built",
  unstated: "Not stated by any source we hold",
};
export const SERVICE_COLOR: Readonly<Record<ServiceState, string>> = {
  in: tokenColor("--accent-green"),
  out: tokenColor("--accent-red"),
  planned: tokenColor("--accent-purple"),
  unstated: tokenColor("--text-secondary"),
};

/** Legend rows, from the same table the map expressions read. */
export function serviceLegendRows(): { state: ServiceState; label: string; color: string; swatch: string }[] {
  return SERVICE_ORDER.map((s) => ({ state: s, label: SERVICE_LABEL[s], color: SERVICE_COLOR[s], swatch: dashSwatch([1, 0], SERVICE_COLOR[s]) }));
}

export type LineColorMode = "type" | "service";
export type LineColorLayer = "submarine_cables" | "pipelines";
export const LINE_COLOR_MODES: readonly { id: LineColorMode; label: string }[] = [
  { id: "service", label: "In service" },
  { id: "type", label: "Type" },
];
/** Cables open on service: type says little there. Pipelines open on type: what a pipe carries reads first, and most
 *  pipelines have no published status. */
export const LINE_COLOR_DEFAULT: Readonly<Record<LineColorLayer, LineColorMode>> = { submarine_cables: "service", pipelines: "type" };
export const LINE_COLOR_KEY = "vt-line-color-by";

export function readLineColorModes(raw: string | null | undefined): Record<LineColorLayer, LineColorMode> {
  const out = { ...LINE_COLOR_DEFAULT };
  let v: Record<string, unknown> | null = null;
  try { v = JSON.parse(raw || "{}"); } catch { return out; } // a damaged preference reads as the default
  for (const k of Object.keys(out) as LineColorLayer[]) if (v?.[k] === "type" || v?.[k] === "service") out[k] = v[k] as LineColorMode;
  return out;
}

/** Keep the choice for the next visit. False = the browser keeps nothing here (private window), so it lasts this visit. */
export function saveLineColorModes(modes: Record<LineColorLayer, LineColorMode>, store: () => Pick<Storage, "setItem">): boolean {
  try { store().setItem(LINE_COLOR_KEY, JSON.stringify(modes)); return true; } catch { return false; }
}
