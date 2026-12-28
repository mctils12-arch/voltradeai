// portAnchorageView.ts — pure helpers for the PORT CONGESTION upgrade of
// the portdwell layer (2026-12-16): ships waiting at anchor outside each
// port, from server/portAnchorage.ts (/api/data/portdwell/anchorage).
// RAW display only — counts and durations; the server's rule and caveat
// text are passed through verbatim, never rewritten here. Hermetic (no
// DOM / map), unit-tested with `npx tsx --test`.
import { tokenColor } from "./designTokens";
import { fmtDateTime } from "./timeDisplay";

export interface WaitingVesselRow {
  mmsi: string; name: string | null; wait_h: number; since: string;
  area: string | null; destination: string; window_edge: boolean;
}
export interface AnchorageSeriesPoint {
  day: string; waiting_avg: number | null; waiting_max: number | null;
  avg_wait_h: number | null; completed: number | null; completed_median_h: number | null;
}
export interface AnchoragePortRow {
  id: string; name: string;
  method: "documented" | "radius";
  areas: number;
  waiting_now: number;
  avg_wait_h: number | null;
  longest_wait_h: number | null;
  longest: WaitingVesselRow | null;
  window_edge_count: number;
  vessels: WaitingVesselRow[];
  completed_waits: number;
  completed_median_h: number | null;
  series: AnchorageSeriesPoint[];
}
export interface AnchoragePayload {
  kind: "raw"; generated_at?: string; window_hours?: number;
  rule?: string; source?: string; caveat?: string; warming_up?: boolean;
  ports?: AnchoragePortRow[];
}

/** Law IV declarations for the anchorage-area outline layer (static NOAA
 *  polygons, ~90 features; one line + one label layer). */
export const maxFeatures = 400;
export const vramBudget = 2; // MB
export const ANCHORAGE_SOURCE_ID = "portdwell-anchorages";
/** Same green as the port-dwell labels (DESIGN.md --accent-green), via the token table. */
export const ANCHORAGE_LINE_COLOR = tokenColor("--accent-green");
export const ANCHORAGE_LAYER_IDS = ["portdwell-anchorage-line", "portdwell-anchorage-label"] as const;

/** Toggle-off teardown: removes every layer and the source this layer adds. */
export function disposeAnchorageLayers(map: { getLayer(id: string): unknown; removeLayer(id: string): void; getSource(id: string): unknown; removeSource(id: string): void } | null | undefined): void {
  if (!map) return;
  for (const id of ANCHORAGE_LAYER_IDS) if (map.getLayer(id)) map.removeLayer(id);
  if (map.getSource(ANCHORAGE_SOURCE_ID)) map.removeSource(ANCHORAGE_SOURCE_ID);
}

/** "under 1 h", "14.2 h", "2 d 3 h" — a duration, not a clock time. */
export function fmtWait(h: number | null | undefined): string {
  if (h == null || !Number.isFinite(h)) return "—";
  if (h < 1) return "under 1 h";
  if (h < 48) return `${(Math.round(h * 10) / 10).toFixed(1)} h`;
  const d = Math.floor(h / 24), rem = Math.round(h - d * 24);
  return rem ? `${d} d ${rem} h` : `${d} d`;
}

const BARS = "▁▂▃▄▅▆▇█";
/** Unicode trend line; a day with no sample is "·" (never drawn as zero). */
export function sparkline(values: Array<number | null>): string {
  const nums = values.filter((v): v is number => v != null && Number.isFinite(v));
  if (!nums.length) return "";
  const lo = Math.min(...nums), hi = Math.max(...nums);
  return values.map((v) => {
    if (v == null || !Number.isFinite(v)) return "·";
    if (hi === lo) return v === 0 ? BARS[0] : BARS[3];
    return BARS[Math.min(BARS.length - 1, Math.round(((v - lo) / (hi - lo)) * (BARS.length - 1)))];
  }).join("");
}

/** Short suffix for the port's map label. */
export function anchorageLabelSuffix(a: AnchoragePortRow | null | undefined): string {
  if (!a) return "";
  return ` · ${a.waiting_now} at anchor`;
}

export interface AnchorageCardPart {
  stats: Array<{ label: string; value: string }>;
  lines: string[];
}

/** The card section: stat chips (waiting now / avg / longest) + body lines
 *  (method, longest ship, waiting list with destinations, 30-day trend,
 *  rule and caveat verbatim). */
export function anchorageCardPart(a: AnchoragePortRow, rule?: string, caveat?: string, generatedAt?: string): AnchorageCardPart {
  const stats = [
    { label: "WAITING", value: String(a.waiting_now) },
    { label: "AVG WAIT", value: fmtWait(a.avg_wait_h) },
    { label: "LONGEST", value: fmtWait(a.longest_wait_h) },
  ];
  const method = a.method === "documented"
    ? `Waiting at anchor (${a.areas} NOAA-charted anchorage area${a.areas === 1 ? "" : "s"})`
    : "Waiting at anchor (ships stopped near the port: no commercial anchorage is charted for it)";
  const lines: string[] = [method + ":"];
  if (a.waiting_now === 0) lines.push("  No ships waiting at anchor now");
  else {
    lines.push(`  ${a.waiting_now} waiting now · average ${fmtWait(a.avg_wait_h)} · longest ${fmtWait(a.longest_wait_h)}`);
    for (const v of a.vessels.slice(0, 5)) {
      lines.push(`  ${v.name || `MMSI ${v.mmsi}`}: ${fmtWait(v.wait_h)}${v.window_edge ? " (≥ 7 d, window edge)" : ""} → ${v.destination}`);
    }
    if (a.vessels.length > 5 || a.waiting_now > a.vessels.length) lines.push(`  … ${a.waiting_now - Math.min(5, a.vessels.length)} more`);
  }
  if (a.completed_waits > 0) lines.push(`  Completed waits in window: ${a.completed_waits} (median ${fmtWait(a.completed_median_h)})`);
  const trend = sparkline((a.series || []).map((s) => s.waiting_avg));
  const sampled = (a.series || []).filter((s) => s.waiting_avg != null).length;
  lines.push(trend
    ? `  At anchor, daily mean, ${(a.series || []).length} d: ${trend}\n  (${sampled} d recorded; · = no record that day)`
    : "  Daily series: recording started — no full day yet");
  if (generatedAt) lines.push(`  As of ${fmtDateTime(Date.parse(generatedAt))}`); // the Local / Zulu setting applies (lib/timeDisplay.ts)
  if (rule) lines.push(`\nRule: ${rule}`);
  if (caveat) lines.push(caveat.replace("RAW counts from our own terrestrial-AIS archive, no predictive claim.",
    "Counted from the ship positions we receive ourselves. This is a reported reading, not a forecast."));
  return { stats, lines };
}

/** Port id -> anchorage row lookup from the payload. */
export function anchorageByPort(p: AnchoragePayload | null | undefined): Map<string, AnchoragePortRow> {
  return new Map((p?.ports || []).map((r) => [r.id, r]));
}
