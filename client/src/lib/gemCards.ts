// The cards of the industry layers read from Global Energy Monitor (coal mines and terminals, iron ore mines, steel and
// chemical plants, LNG shipyards, methane plumes). A card draws four chips: only short values go there, and owner,
// products and the rest are rows, so nothing is cut or lost. The source's codes are spelled out; a value it leaves
// "unknown" is one row, never a chip.
//
// Honesty: these are GEM's catalogue entries. Nothing here says a site is working, or how much it makes, beyond what GEM lists.
//
// Hermetic: no React, no maplibre. `npx tsx --test client/src/lib/gemCards.test.ts`.

import { chipsAndRows, notPublishedRow, plainDate, shareWords, type KV } from "./cardText";
import {
  CHEMICAL_FEEDSTOCK_LABEL, COAL_CATEGORY_LABEL, COAL_TERMINAL_TYPE_LABEL, IRON_ORE_STATUS_LABEL, IRON_STEEL_TECH_LABEL,
  summarizeFurnaceUnits, type MethaneMatchKind, type SteelFurnaceUnitLike,
} from "./mapIcons";
import { fmtKm, kilotonnesWords } from "./units";

type Props = Record<string, unknown>;
const EMPTY = /^(null|undefined|unknown|n\/a|-+|not stated|none|)$/i;
const str = (v: unknown): string | null => { const s = v == null ? "" : String(v).trim(); return EMPTY.test(s) ? null : s; };
const num = (v: unknown): number | null => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));
const company = (v: unknown): string | null => { const s = str(v); return s && shareWords(s); };
const list = (v: unknown): string | null => str(v)?.split(/\s*;\s*/).filter(Boolean).join(", ") ?? null;
const cap = (s: string | null): string | null => s && s[0].toUpperCase() + s.slice(1);
/** A year or date as listed: "2009.0" -> "2009", "2024-06-01" -> "Jun 1, 2024". */
const when = (v: unknown): string | null => { const s = str(v)?.replace(/\.0$/, ""); return s ? plainDate(s) : null; };

export interface GemCard { title: string; subtitle: string; stats: KV[]; facts: KV[]; sourceTag: string; body: string; sourceUrl?: string }

type Item = { label: string; value: string | null; /** named in the "Not published" row when the source has none */ ask?: string; /** never a chip */ row?: boolean };
function card(p: Props, title: string, subtitle: Array<string | null>, items: Item[], tracker: string, lead?: string): GemCard {
  const chips = chipsAndRows(items.filter((i) => !i.row));
  const facts = [...chips.facts, ...items.filter((i) => i.row && i.value).map((i) => ({ label: i.label, value: i.value! }))];
  const none = notPublishedRow(items.filter((i) => i.ask && !i.value).map((i) => i.ask!));
  if (none) facts.push(none);
  return {
    title, subtitle: subtitle.filter(Boolean).join(" · "), stats: chips.stats, facts, sourceTag: "GEM",
    body: `${lead ? `${lead}\n\n` : ""}As Global Energy Monitor lists it: a catalogue entry, not a reading of what the site is doing now.\n\nSource: Global Energy Monitor, ${tracker} (CC BY 4.0).`,
    sourceUrl: str(p.wiki) ?? undefined,
  };
}
const positionRow = (v: unknown): Item => ({ label: "Position", value: cap(str(v))?.toLowerCase() === "approximate" ? "Approximate" : cap(str(v)), row: true });

export function coalMineCard(p: Props): GemCard {
  const cat = COAL_CATEGORY_LABEL[String(p.category)] ?? cap(str(p.category)) ?? "Coal mine feature";
  const grade = str(p.coalGrade), GRADE: Record<string, string> = { Met: "Metallurgical", "Thermal & Met": "Thermal and metallurgical" };
  const owners = company(p.owners), parent = company(p.parent);
  return card(p, str(p.mineName) ?? cat, [cat, str(p.subcategory)], [
    { label: "Coal", value: grade && (GRADE[grade] ?? grade), ask: "coal grade" },
    { label: "Country", value: str(p.country) },
    { label: "Feature", value: cat, row: true },
    { label: "Owner", value: owners, ask: "owner", row: true },
    { label: "Parent company", value: parent !== owners ? parent : null, row: true },
    { label: "Mine number at GEM", value: str(p.mineId), row: true },
    { label: "Listed as of", value: when(p.dataSourceDate), row: true },
  ], "Coal Mine Boundaries and Methane Sources", str(p.description) ?? undefined);
}

export function coalTerminalCard(p: Props): GemCard {
  const role = COAL_TERMINAL_TYPE_LABEL[String(p.typeClass)] ?? null, status = str(p.status);
  const mt = num(p.capacityMt), product = list(p.productType);
  return card(p, str(p.name) ?? "Coal terminal", ["Coal terminal", status?.toLowerCase() ?? null], [
    { label: "Status", value: status, ask: "status" },
    { label: "Role", value: role === "Role not stated" ? null : role, ask: "role" },
    { label: "Country", value: str(p.country) },
    { label: "Capacity", value: mt == null ? null : `${mt.toLocaleString("en-US")} million tonnes a year`, ask: "capacity", row: true },
    { label: "Owner", value: company(p.owner), ask: "owner", row: true },
    { label: "Handles", value: product, row: true },
    { label: "Part of", value: str(p.parentPort), row: true },
    { label: "Started", value: when(p.startYear), row: true },
    { label: "Retired", value: when(p.retiredYear), row: true },
    positionRow(p.locationAccuracy),
  ], "Global Coal Terminals Tracker");
}

export function ironOreMineCard(p: Props): GemCard {
  const status = p.status === "unknown" ? null : IRON_ORE_STATUS_LABEL[String(p.status)] ?? cap(str(p.status));
  const kt = (v: unknown, perYear = true) => { const n = num(v); return n == null ? null : kilotonnesWords(n, perYear); };
  const owner = company(p.owner), parent = company(p.parent);
  return card(p, str(p.name) ?? "Iron ore mine", ["Iron ore mine", status?.toLowerCase() ?? null], [
    { label: "Status", value: status, ask: "status" },
    { label: "Country", value: str(p.country) },
    { label: "Production in 2024", value: kt(p.production2024Kt, false), ask: "2024 production", row: true },
    { label: "Design capacity", value: kt(p.designCapacityKt), ask: "design capacity", row: true },
    { label: "Owner", value: owner, ask: "owner", row: true },
    { label: "Parent company", value: parent !== owner ? parent : null, row: true },
    { label: "Started", value: when(p.startDate), row: true },
    { label: "Stopped", value: when(p.stopDate), row: true },
    { label: "Total reserves", value: kt(p.totalReservesKt, false), row: true },
    { label: "Total resource", value: kt(p.totalResourceKt, false), row: true },
    positionRow(p.coordinateAccuracy),
  ], "Global Iron Ore Mines Tracker");
}

const EQUIPMENT: Readonly<Record<string, string>> = {
  BF: "blast furnace", BOF: "basic oxygen furnace", EAF: "electric arc furnace", DRI: "direct reduced iron", IF: "induction furnace", OHF: "open hearth furnace",
  "Steel other/unspecified": "other steelmaking", "Iron other/unspecified": "other ironmaking",
};
/** GEM's equipment codes, "BF; BOF" -> "Blast furnace, basic oxygen furnace". */
export const steelEquipmentWords = (v: unknown): string | null =>
  cap(str(v)?.split(/\s*[;,]\s*/).filter(Boolean).map((x) => EQUIPMENT[x] ?? x).join(", ") ?? null);

export function steelPlantCard(p: Props): GemCard {
  const tech = IRON_STEEL_TECH_LABEL[String(p.technology)] ?? null;
  let units: SteelFurnaceUnitLike[] = [];
  try { units = typeof p.units === "string" ? JSON.parse(p.units || "[]") : Array.isArray(p.units) ? p.units : []; }
  catch (e) { console.warn("[VT] steel plant furnace list unreadable:", e); }
  const furnaces = summarizeFurnaceUnits(units), workers = num(p.workforceSize), owner = company(p.owner), parent = company(p.parent);
  const c = card(p, str(p.name) ?? "Steel plant", ["Iron and steel plant", tech === "Technology not stated" ? null : tech?.toLowerCase() ?? null], [
    { label: "Country", value: str(p.country) },
    { label: "Workers", value: workers == null ? null : workers.toLocaleString("en-US"), ask: "workforce" },
    { label: "Furnaces", value: units.length ? String(units.length) : null, ask: "furnaces" },
    { label: "Makes", value: cap(list(p.categorySteelProduct)), ask: "products", row: true },
    { label: "Main equipment", value: steelEquipmentWords(p.technologyRaw), ask: "equipment", row: true },
    { label: "Owner", value: owner, ask: "owner", row: true },
    { label: "Parent company", value: parent !== owner ? parent : null, row: true },
    { label: "State ownership", value: p.soeStatus === "Full" ? "Fully state-owned" : p.soeStatus === "Partial" ? "Partly state-owned" : null, row: true },
    { label: "Started", value: when(p.startDate), row: true },
    { label: "Idled", value: when(p.idledDate), row: true },
    { label: "Retired", value: when(p.retiredDate), row: true },
    positionRow(p.coordinateAccuracy),
  ], "Global Iron and Steel Tracker", furnaces.length ? `Furnaces listed:\n${furnaces.join("\n")}` : undefined);
  return c;
}

export function chemicalPlantCard(p: Props): GemCard {
  const family = p.feedstockFamily === "other" ? null : CHEMICAL_FEEDSTOCK_LABEL[String(p.feedstockFamily)] ?? null;
  return card(p, str(p.name) ?? "Chemical plant", ["Chemical plant", family], [
    { label: "Country", value: str(p.country) },
    { label: "Main products", value: cap(list(p.primaryProducts)), ask: "products", row: true },
    { label: "Other products", value: cap(list(p.secondaryProducts)), row: true },
    { label: "Made from", value: cap(list(p.feedstockRaw)), ask: "feedstock", row: true },
    { label: "Owner", value: company(p.owner), ask: "owner", row: true },
    positionRow(p.coordinateAccuracy),
  ], "Global Chemicals Inventory");
}

export function lngShipyardCard(p: Props): GemCard {
  const n = (v: unknown) => (num(v) ?? 0).toLocaleString("en-US"), country = str(p.country), cbm = num(p.totalCapacityCbm);
  return card(p, str(p.shipbuilder) ?? "Shipyard", [country ? `Shipyard in ${country}` : "Shipyard", `${n(p.carrierCount)} LNG carriers`], [
    { label: "Active", value: n(p.activeCount) },
    { label: "On order", value: n(p.onOrderCount) },
    { label: "Proposed", value: n(p.proposedCount) },
    { label: "Country", value: country, row: true },
    { label: "Cargo space of its ships", value: cbm == null ? null : `${cbm.toLocaleString("en-US")} cubic metres (${n(p.knownCapacityCount)} of ${n(p.carrierCount)} ships state theirs)`, ask: "cargo space", row: true },
    positionRow(p.coordinateAccuracy),
  ], "Global LNG Carrier Tracker", "The yard where these ships were or will be built. It is not where the ships are.");
}

export interface MethaneAsset { id: string; name?: string | null; kind: string; distanceKm: number; operator?: string | null; owner?: string | null; parent?: string | null }
/** How far from a plume we look for a listed site (server/gemMethaneProximity.ts MATCH_RADIUS_KM). */
export const METHANE_RADIUS_KM = 2;
export const METHANE_NEAR: Readonly<Record<MethaneMatchKind, string>> = { oil_gas_extraction: "Oil or gas field", coal_mine: "Coal mine", unmatched: "None" };
export function methanePlumeCard(p: Props, asset: MethaneAsset | null): GemCard {
  const rate = num(p.emissionsKgHr), pm = num(p.emissionsUncertaintyKgHr), within = fmtKm(METHANE_RADIUS_KM, 1);
  const c = card(p, str(p.name) ?? "Methane plume", ["Methane plume seen by satellite", str(p.country)], [
    { label: "Seen on", value: when(str(p.observedAt)?.slice(0, 10)) },
    { label: "Reported by", value: [str(p.provider), str(p.instrument)].filter(Boolean).join(", ") || null, row: true },
    { label: "Rate, by model", value: rate == null ? null : `${rate.toFixed(1)} kg an hour${pm == null ? "" : ` (±${pm.toFixed(1)})`}`, ask: "emission rate", row: true },
    { label: "Kind of site", value: cap(str(p.infrastructureType)), row: true },
    { label: "Nearest listed site", value: asset ? `${str(asset.name) ?? asset.id} (${asset.kind === "coal_mine" ? "coal mine" : "oil or gas field"}), ${fmtKm(asset.distanceKm, 2)} away` : `None listed within ${within}`, row: true },
    { label: "Its operator", value: asset ? company(asset.operator) : null, row: true },
    { label: "Its owner", value: asset ? company(asset.owner) : null, row: true },
    { label: "Its parent company", value: asset ? company(asset.parent) : null, row: true },
  ], "Global Methane Emitters Tracker, Oil and Gas Extraction Tracker and Global Coal Mine Tracker");
  c.body = [
    asset ? `Near is not the same as from: the plume may come from something else close by.${p.ambiguousMatch === true || p.ambiguousMatch === "true" ? " A second listed site is almost as close." : ""}` : null,
    "A reported satellite reading, not a forecast.",
    c.body.slice(c.body.lastIndexOf("Source:")),
  ].filter(Boolean).join("\n\n");
  return c;
}
