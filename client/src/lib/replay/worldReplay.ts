// WORLD REPLAY (human directive 2026-12-04): "every single airplane that
// comes online through the entire day is shown and tracked … every single
// ship … the entire world is moving. And you can go back, zoom in, slow it
// down, pause it". The Time Machine replayed ONE kind at a time (aircraft OR
// vessels). The "world" choice runs one FleetReplayController per kind on the
// same map and ONE clock: the first kind leads (its playhead is the clock),
// every other kind follows it frame by frame (FleetReplayController's
// `clock` option). Dated layers already follow the global time axis the
// leader publishes (lib/timeAxis), so imagery moves with the same instant.
//
// Pure module: which kinds a Time Machine choice replays, and each kind's
// GL layer id — testable headless with `npx tsx --test`.

import type { ReplayKind } from "../air/fleetReplayController.js";

export const WORLD_CHOICE = "world";

/** kinds replayed for a Time Machine choice; the FIRST one leads the clock */
export function replayKindsFor(choice: string): ReplayKind[] {
  if (choice === WORLD_CHOICE) return ["aircraft", "vessels"];
  if (choice === "aircraft" || choice === "vessels") return [choice];
  return [];
}

/** one GL layer per kind so two controllers never share a layer id; the
 *  aircraft id stays the one the visual harness already reads */
export function replayLayerId(kind: ReplayKind): string {
  return kind === "aircraft" ? "fleet-replay-3d" : `fleet-replay-3d-${kind}`;
}

// ── REPLAY WINDOW MANIFEST (Part B step 1, 2026-12-05) ──────────────────────
// The Time Machine asks the server ONCE per window what each replayed layer
// actually holds (GET /api/data/replay/window, server/replayWindow.ts) and
// draws it under the scrub bar: recorded stretches, gaps, and a plain line
// when a layer has nothing for the window ("an empty sea is missing data").
// Coverage there is per archive hour file, global — never per viewport.

/** the subset of the server's LayerManifest the scrub bar reads */
export interface ReplayManifestLayer {
  layer: string;
  label: string;
  grain: "hour" | "day";
  coverage: "known" | "unknown";
  status: "full" | "partial" | "none" | "unknown";
  holds: { from: number; to: number } | null;
  units: { past: number; held: number; local: number; r2: number; missing: number; expired: number; future: number };
  gaps: Array<{ from: number; to: number; reason: "missing" | "expired" }>;
  gaps_total: number;
  note?: string;
}
export interface ReplayManifest {
  window: { from: number; to: number };
  layers: ReplayManifestLayer[];
  generated_at: string;
}

/** a map view as the manifest's bbox: longitudes wrapped into -180..180 (a
 *  view wider than the world is the world), latitudes clamped. Pure. */
export function manifestBbox(w: number, s: number, e: number, n: number): [number, number, number, number] {
  const lat = (v: number) => Math.max(-90, Math.min(90, v));
  const wrap = (v: number) => ((((v + 180) % 360) + 360) % 360) - 180;
  if (!(e - w < 360)) return [-180, lat(s), 180, lat(n)];
  let W = wrap(w), E = wrap(e);
  if (W === E) { W = -180; E = 180; }
  if (E === -180 && e > w) E = 180; // a view ending exactly on the seam
  return [W, lat(s), E, lat(n)];
}

export function replayManifestUrl(kinds: readonly string[], fromSec: number, toSec: number,
  bbox: [number, number, number, number], zoom: number, stepSec: number): string {
  return `/api/data/replay/window?layers=${kinds.map(encodeURIComponent).join(",")}` +
    `&from=${Math.floor(fromSec)}&to=${Math.floor(toSec)}` +
    `&bbox=${bbox.map((v) => Number(v.toFixed(4))).join(",")}` +
    `&zoom=${Number(zoom.toFixed(2))}&step=${stepSec}`;
}

/** a manifest answer, or null for anything that is not one (the client then
 *  shows no coverage rather than a wrong one) */
export function asReplayManifest(d: unknown): ReplayManifest | null {
  const m = d as ReplayManifest | null;
  if (!m || typeof m !== "object" || !m.window || !Array.isArray(m.layers)) return null;
  if (!Number.isFinite(m.window.from) || !Number.isFinite(m.window.to) || !(m.window.to > m.window.from)) return null;
  return m;
}

export type CoverageState = "held" | "missing" | "expired";
export interface CoverageSegment { left: number; width: number; state: CoverageState; from: number; to: number }

/** The scrub bar's strip for one layer: held stretches and gaps as percent
 *  offsets of the window. Held = inside `holds` and in no listed gap; when
 *  the server cut the gap list (gaps_total > listed), nothing past the last
 *  listed gap is drawn as held — unlisted is not recorded. Pure. */
export function coverageSegments(l: ReplayManifestLayer, fromSec: number, toSec: number): CoverageSegment[] {
  const span = toSec - fromSec;
  if (!(span > 0) || l.coverage !== "known") return [];
  const gaps = l.gaps.slice().sort((a, b) => a.from - b.from);
  const raw: Array<{ from: number; to: number; state: CoverageState }> = gaps.map((g) => ({ from: g.from, to: g.to, state: g.reason }));
  if (l.holds) {
    const truncated = l.gaps_total > l.gaps.length;
    const end = truncated && gaps.length ? Math.min(l.holds.to, gaps[gaps.length - 1].to) : l.holds.to;
    let cursor = l.holds.from;
    for (const g of gaps) {
      if (g.to <= cursor) continue;
      if (g.from >= end) break;
      if (g.from > cursor) raw.push({ from: cursor, to: g.from, state: "held" });
      cursor = Math.max(cursor, g.to);
    }
    if (cursor < end) raw.push({ from: cursor, to: end, state: "held" });
  }
  const pct = (t: number) => Math.max(0, Math.min(100, ((t - fromSec) / span) * 100));
  return raw
    .map((r) => ({ ...r, left: pct(r.from), width: pct(r.to) - pct(r.from) }))
    .filter((r) => r.width > 0)
    .sort((a, b) => a.left - b.left);
}

/** short label for the strip's row, by replay kind */
export function coverageRowLabel(l: ReplayManifestLayer): string {
  return l.layer === "aircraft" ? "Planes" : l.layer === "vessels" ? "Ships" : l.layer === "gnss" ? "GPS" : l.layer === "tfr" ? "TFRs" : l.layer === "grid" ? "Grid" : l.layer === "chokepoints" ? "Straits" : l.label;
}

/** the server's unit counts, or null when they cannot be printed as they are:
 *  a count is a whole number >= 0, and no part exceeds the units in the past */
export function saneUnits(u: ReplayManifestLayer["units"] | null | undefined): ReplayManifestLayer["units"] | null {
  if (!u) return null;
  const whole = (v: unknown) => typeof v === "number" && Number.isInteger(v) && v >= 0;
  if (![u.past, u.held, u.local, u.r2, u.missing, u.expired, u.future].every(whole)) return null;
  if (u.held > u.past || u.expired > u.past || u.missing > u.past) return null;
  return u;
}

/**
 * The plain sentence for a layer that is not fully recorded (null when it
 * is). The server counts every archive unit (hour or day file) the window
 * TOUCHES, the first and last possibly only in part; with the window given
 * and not on unit boundaries (a flight's 02:14 to 04:27) the sentence says
 * so. Counts that do not add up are never printed (2026-12-08: a fixture
 * served held = -1 and the panel read "Planes: -1 of 2 hours recorded").
 */
export function coverageLine(l: ReplayManifestLayer, win?: { from: number; to: number }): string | null {
  const name = coverageRowLabel(l);
  if (l.coverage !== "known" || l.status === "unknown") return `${name}: what this window holds is unknown (the archive could not be listed).`;
  if (l.status === "full") return null;
  const unit = l.grain === "hour" ? "hour" : "day";
  if (l.status === "none") {
    const empty = l.layer === "vessels" ? " An empty sea in this replay is missing data, not an empty sea."
      : l.layer === "aircraft" ? " An empty sky in this replay is missing data, not an empty sky."
      : l.layer === "gnss" ? " No cells in this replay means no data, not clean GPS."
      : l.layer === "tfr" ? " No restrictions drawn here means no record, not open airspace."
      : l.layer === "grid" ? " No grid reading here means no record, not a quiet grid."
      : l.layer === "chokepoints" ? " No strait counts here means no record, not a closed strait." : "";
    return `${name}: no recorded data in this window.${empty}`;
  }
  const u = saneUnits(l.units);
  if (!u) return `${name}: partly recorded; the gaps are marked on the bar (the archive's hour count for this window does not add up, so it is not shown).`;
  const plural = (n: number) => `${unit}${n === 1 ? "" : "s"}`;
  const expired = u.expired > 0 ? `, ${u.expired} ${plural(u.expired)} past the replay retention` : "";
  const unitSec = l.grain === "hour" ? 3600 : 86400;
  const ragged = !!win && (win.from % unitSec !== 0 || win.to % unitSec !== 0);
  return ragged
    ? `${name}: ${u.held} of the ${u.past} archive ${plural(u.past)} this window touches recorded (the first and last only in part)${expired}; the gaps are marked on the bar.`
    : `${name}: ${u.held} of ${u.past} ${plural(u.past)} recorded${expired}; the gaps are marked on the bar.`;
}

/** one status line per kind, in replay order ("812 aircraft · 340 vessels") */
export function worldCountsText(parts: Array<{ kind: ReplayKind; shown: number; seen: number } | null>): string {
  return parts
    .filter((p): p is { kind: ReplayKind; shown: number; seen: number } => !!p)
    .map((p) => `${p.shown} ${p.kind}${p.seen > p.shown ? ` (of ${p.seen})` : ""}`)
    .join(" · ");
}
