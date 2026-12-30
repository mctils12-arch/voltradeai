// What a thing is called in the "Which one?" list and beside the mouse, for the layers whose features keep their name
// under a short key or in capitals: without this the list showed a code ("WA00262") or only the layer's name.
//
// Hermetic. `npx tsx --test client/src/lib/pickLabels.test.ts`.

import { plainDate, titleCaseName } from "./cardText";
import { gridAreaLabel, isGridArea } from "./gridAreas";
import { nuclearTestName, quakePlace } from "./hazardCards";
import { militaryTitle } from "./militaryCard";

type Props = Record<string, unknown>;
const str = (v: unknown): string => (typeof v === "string" || typeof v === "number" ? String(v).trim() : "");

/** A name the list of substations made up for one it had none for ("TAP142760", "UNKNOWN107655") is no name. */
export const substationName = (n: unknown): string => (/^(TAP|UNKNOWN|NOT AVAILABLE)\s*\d*$/i.test(str(n)) ? "" : titleCaseName(str(n)));
const quake = (m: unknown, place: unknown): string => [str(m) && `M${str(m)}`, quakePlace(place)].filter(Boolean).join(", ");

const BY_LAYER: ReadonlyArray<[RegExp, (p: Props) => string]> = [
  [/^nuke-(pts|year)$/, (p) => nuclearTestName(p.n, p.d)],
  [/^(nukefac|nukeacc)-/, (p) => str(p.n)],
  [/^dams-/, (p) => str(p.n) || (str(p.id) ? `Dam ${str(p.id)}` : "")],
  [/^refineries$/, (p) => (str(p.site) ? `${titleCaseName(str(p.site))} refinery` : "")],
  [/^(critical-minerals|offshore-platforms)$/, (p) => str(p.n)],
  [/^mil-inst-/, militaryTitle],
  [/^pipelines-/, (p) => str(p.n) || (str(p.op) ? `${str(p.op)} pipeline` : "")],
  [/^rail-network-/, (p) => str(p.ln)],
  [/^comm-towers/, (p) => (str(p.o) ? `Tower, ${str(p.o)}` : "")],
  [/^plate-readers/, (p) => (str(p.op) ? `License plate reader, ${str(p.op)}` : "")],
  [/^asset-events-incidents/, (p) => [str(p.op) && titleCaseName(str(p.op)), str(p.year)].filter(Boolean).join(", ")],
  [/^roads-/, (p) => str(p.ref)],
  [/^(pfas-pts|superfund-pts|wv-pts|rivergauges)/, (p) => titleCaseName(str(p.name) === "null" ? "" : str(p.name))],
  [/^earthquakes-/, (p) => quake(p.mag, p.place)],
  [/^qh-/, (p) => quake(p.m, p.pl)],
  [/^meteors-/, (p) => (str(p.date) ? `Meteor blast, ${plainDate(str(p.date).slice(0, 10))}` : "")],
  [/^trains-/, (p) => (str(p.label) ? `Train ${str(p.label)}` : "")],
  [/^buoys-/, (p) => (str(p.station) ? `Buoy ${str(p.station)}` : "")],
  [/^coalmine-/, (p) => str(p.mineName)],
  [/^lngshipyard-/, (p) => str(p.shipbuilder)],
  [/^powergrid_hifld_sub/, (p) => substationName(p.name) || "Substation"],
];

/** The name to show for a feature of `layerId`; "" where this file has nothing to add. */
export function pickLabel(layerId: string, p: Props | null | undefined): string {
  if (!p) return "";
  if (isGridArea(layerId)) return gridAreaLabel(p);
  return BY_LAYER.find(([re]) => re.test(layerId))?.[1](p) ?? "";
}
