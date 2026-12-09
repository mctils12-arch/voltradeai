// Reported submarine cable faults on the /data map (map work order Part 3 item 6,
// first shipped form, 2026-12-08). Data: client/public/cables/cable_faults.json,
// built by scripts/cable_faults_build.py from datacore/cable_faults_2026.json.
//
// Every row is what a NAMED SOURCE reported (Taiwan's MODA fault register,
// Pakistan's PTA, ABC News …), with the page it was read at. Nothing here is
// detected by us: the detector has not passed ladder gate 1 (our vessel archive
// covers too little of where faults happen), so the Legend says fault detection
// is not available yet, and every card says "reported by <source>; not detected
// by us".
//
// A marker exists only where the source NAMES A PLACE (Changi, Chung Hom Kok,
// Dongyin, Perth): it sits at that place's Wikidata coordinates, drawn as a
// hollow registry symbol, and its card says the fault's own position is not
// published. A fault reported only by sea area has no point; it is attached to
// its cable's card by Wikidata id when the cable is on the map.
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/cableFaults.test.ts`.

export interface ReportedFault {
  id: string; cable: string; wd?: string | null; what: string; where: string; start: string; end?: string | null;
  repair_ships?: string[]; source: string; read_at: string; primary?: string; anchor?: { name: string; wd: string };
  /** set by the build against the record's review date: an `end` after it is a SCHEDULED end, not a repair */
  open?: boolean;
}
export interface FaultDoc {
  compiled?: string; reviewed?: string; count?: number; with_marker?: number;
  detector?: { status: string; gate1: string; why: string };
  faults: ReportedFault[];
  markers: { type: "FeatureCollection"; features: unknown[] };
}

export const FAULT_SOURCE_ID = "cable-faults-reported";
export const FAULT_LAYER_ID = "cable-faults-reported";
export const FAULT_ICON = "vt-cable-fault";
/** open = no repair date reported yet; closed = the source reported the repair */
export const FAULT_COLOR_OPEN = "#f97316";
export const FAULT_COLOR_CLOSED = "#94a3b8";
export const FAULT_MAX_FEATURES = 500;
export const FAULT_LEGEND_OPEN = "Reported cable fault, no repair reported yet (marker at the place the source names)";
export const FAULT_LEGEND_CLOSED = "Reported cable fault, repair reported";
/** Said once in the Legend: the absence of detection is stated, not silent. */
export const FAULT_DETECTION_NOTE =
  "Fault detection: not available yet. Our vessel archive covers too little of where faults happen to test a detector, so only faults reported by a named source are shown, and the list is not complete.";
export const NOT_DETECTED = "not detected by us";

const fmtDay = (d: string | null | undefined): string | null => (d && /^\d{4}-\d{2}-\d{2}$/.test(d) ? d : null);

/** "2026-11-18 to 2026-11-28" | "since 2026-07-26 (no repair reported)" */
export function faultPeriod(f: Pick<ReportedFault, "start" | "end" | "open">): string {
  const s = fmtDay(f.start), e = fmtDay(f.end ?? null);
  // an end the source states that lies after the record's review date is a scheduled end, not a repair
  if (s && e && f.open === true) return `${s} to ${e} (end scheduled by the source; not reported done)`;
  if (s && e) return `${s} to ${e}`;
  return s ? `since ${s} (no repair reported)` : "date not stated";
}

export function faultSourceLine(f: ReportedFault): string {
  return `reported by ${f.source}; ${NOT_DETECTED}`;
}

/** The faults reported on one cable, joined by its Wikidata id only (never by name). */
export function faultsForCable(qid: string | null | undefined, doc: FaultDoc | null | undefined): ReportedFault[] {
  if (!qid || !/^Q\d+$/.test(qid)) return [];
  return (doc?.faults || []).filter((f) => f.wd === qid).sort((a, b) => b.start.localeCompare(a.start));
}

/** One fact row per fault for a cable card: "2026-11-18 to 2026-11-28: <what> (reported by PTA; not detected by us)". */
export function faultFactRows(faults: ReportedFault[]): { label: string; value: string }[] {
  return faults.map((f, i) => ({
    label: faults.length > 1 ? `Reported fault ${i + 1}` : "Reported fault",
    value: `${faultPeriod(f)}: ${f.what} Where: ${f.where}. (${faultSourceLine(f)})`,
  }));
}

export interface FaultCard {
  title: string; subtitle: string; body: string;
  stats: { label: string; value: string }[];
  facts: { label: string; value: string }[];
  links: { label: string; href: string }[];
  sourceTag: string; sourceUrl: string;
}

/** The card of a fault marker. */
export function faultDetail(fid: unknown, doc: FaultDoc | null | undefined): FaultCard | null {
  const f = (doc?.faults || []).find((x) => x.id === String(fid));
  if (!f) return null;
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("What the source reported", f.what);
  add("When", faultPeriod(f));
  add("Where (source's words)", f.where);
  if (f.anchor) add("Marker", `At ${f.anchor.name}, the place the source names (Wikidata ${f.anchor.wd}). The fault's own position is not published.`);
  add("Repair ships named", f.repair_ships?.length ? f.repair_ships.join(", ") : null);
  add("Reported by", f.source);
  add("Primary source", f.primary && f.primary !== f.source ? f.primary : null);
  add("Detected by us", "No. Fault detection is not available yet (it has not passed validation on our data).");
  const others = (doc?.faults || []).filter((x) => x.id !== f.id && x.cable === f.cable);
  if (others.length) add("Other reports on this cable", others.map((x) => `${faultPeriod(x)}: ${x.what}`).join(" | "));
  const stats = [
    { label: "Since", value: (fmtDay(f.start) || "").slice(0, 7) },
    { label: "Status", value: f.end && f.open !== true ? "repaired" : "open" },
  ].filter((s) => s.value);
  return {
    title: `Reported fault: ${f.cable}`,
    subtitle: faultSourceLine(f),
    body: `A record of what ${f.source} reported, read at ${f.read_at}. Not a measurement of ours.`,
    stats, facts,
    links: [{ label: "Where we read it", href: f.read_at }],
    sourceTag: "REPORTED", sourceUrl: f.read_at,
  };
}

// ── map wiring (structural map type) ────────────────────────────────────────
export interface FaultMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

export function faultLayerDef(): Record<string, unknown> {
  return {
    id: FAULT_LAYER_ID, type: "symbol", source: FAULT_SOURCE_ID,
    layout: {
      "icon-image": FAULT_ICON,
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.45, 6, 0.6, 10, 0.75],
      "icon-allow-overlap": true, "icon-ignore-placement": true,
    },
    paint: {
      "icon-color": ["case", ["==", ["get", "open"], true], FAULT_COLOR_OPEN, FAULT_COLOR_CLOSED],
      "icon-halo-color": "#0b1220", "icon-halo-width": 1,
    },
  };
}

export function addFaultLayer(map: FaultMap, doc: FaultDoc, beforeId?: string): void {
  const feats = (doc?.markers?.features || []).slice(0, FAULT_MAX_FEATURES);
  if (!map.getSource(FAULT_SOURCE_ID)) {
    map.addSource(FAULT_SOURCE_ID, { type: "geojson", data: { type: "FeatureCollection", features: feats },
      attribution: "Reported faults: Taiwan MODA, PTA, ABC News and others (see each card)" });
  }
  if (!map.getLayer(FAULT_LAYER_ID)) map.addLayer(faultLayerDef(), beforeId);
}

export function removeFaultLayer(map: FaultMap): boolean {
  try {
    if (map.getLayer(FAULT_LAYER_ID)) map.removeLayer(FAULT_LAYER_ID);
    if (map.getSource(FAULT_SOURCE_ID)) map.removeSource(FAULT_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** One status-line sentence: how many faults are shown and how. */
export function faultStatusNote(doc: FaultDoc | null | undefined): string {
  if (!doc?.faults?.length) return "";
  const n = doc.faults.length, m = doc.with_marker ?? 0;
  return ` ${n} cable fault${n === 1 ? "" : "s"} reported in ${doc.compiled?.slice(0, 4) || "2026"} by named sources (${m} marked at the place the source names; the rest have no published location). Not detected by us; the list is not complete${doc.reviewed ? ` (last reviewed ${doc.reviewed})` : ""}.`;
}
