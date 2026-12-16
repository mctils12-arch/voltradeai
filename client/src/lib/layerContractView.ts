// layerContractView.ts — the layer panel's reading of each layer's freshness
// contract (server/layerContract.ts, served on GET /api/data/layers as
// `contract`). Pure: what the chip says and how loud it is.
//
// Rule (owner directive 2026-12-15, "nothing pretends to be live when it
// isn't"): a layer whose source is late, stale or has no record says so on its
// own row, with its age, and its row is dimmed. A layer the server cannot judge
// (browser-fetched, static, base) shows no verdict chip here; the Data quality
// page lists why.

export type LayerVerdict = "fresh" | "late" | "stale" | "dead" | "idle" | "event" | "session" | "off" | "unjudged";
export interface LayerContractLite {
  source: string;
  row: string | null;
  status: LayerVerdict;
  alarm: boolean;
  age_h: number | null;
  newest: string | null;
  note: string;
}

/** an age in hours, read at a glance: 40 m, 5.2 h, 93 d */
export function fmtAgeH(h: number | null): string {
  if (h == null || !Number.isFinite(h)) return "";
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} m`;
  if (h < 48) return `${h.toFixed(1)} h`;
  return `${Math.round(h / 24)} d`;
}

export interface ContractChip { text: string; tone: "alarm" | "warn" | "ok" | "quiet"; title: string }

/** The chip for a layer row, or null when there is nothing honest to show.
 *  `hasStreamChip`: the row already shows the older streams-inventory age chip,
 *  so a fresh verdict adds nothing; an alarm is still shown. */
export function contractChip(c: LayerContractLite | null | undefined, hasStreamChip = false): ContractChip | null {
  if (!c || c.status === "unjudged") return null;
  const age = fmtAgeH(c.age_h);
  const title = c.note;
  switch (c.status) {
    case "dead": return { text: "no data", tone: "alarm", title };
    case "stale": return { text: age ? `stale · ${age} old` : "stale", tone: "alarm", title };
    case "late": return { text: age ? `late · ${age} old` : "late", tone: "warn", title };
    case "fresh": return hasStreamChip ? null : { text: age ? `${age} old` : "fresh", tone: "ok", title };
    case "off": return { text: "out of season", tone: "quiet", title };
    case "event": return hasStreamChip ? null : { text: age ? `last event ${age} ago` : "on events", tone: "quiet", title };
    case "session": return hasStreamChip ? null : { text: age ? `built ${age} ago` : "session-built", tone: "quiet", title };
    case "idle": return null;
    default: return null;
  }
}

/** One row of GET /api/data/freshness `layers` (server/layerContract.ts layerHealthList). */
export interface LayerHealthEntry extends LayerContractLite { id: string; name: string }

export const SOURCE_LABEL: Record<string, string> = {
  row: "judged by the server", client: "fetched by the browser", "server-live": "served live, no record yet",
  static: "bundled reference", base: "basemap / computed", planned: "not wired",
};

/** "261 layers: 3 flagged (2 stale, 1 no data) · 210 judged current · 48 the server cannot judge (14 browser-fetched …)" */
export function layerHealthSummary(list: readonly LayerHealthEntry[]): string {
  const flagged = list.filter((e) => e.alarm);
  const judged = list.filter((e) => e.status !== "unjudged" && !e.alarm);
  const unjudged = list.filter((e) => e.status === "unjudged");
  const by = (xs: readonly LayerHealthEntry[], key: (e: LayerHealthEntry) => string) => {
    const m = new Map<string, number>();
    for (const e of xs) m.set(key(e), (m.get(key(e)) ?? 0) + 1);
    return [...m].map(([k, n]) => `${n} ${k}`).join(", ");
  };
  const lab = (s: string) => (s === "dead" ? "no data" : s);
  return `${list.length} layers: ${flagged.length} flagged${flagged.length ? ` (${by(flagged, (e) => lab(e.status))})` : ""}` +
    ` · ${judged.length} judged current or quiet by design` +
    ` · ${unjudged.length} the server cannot judge${unjudged.length ? ` (${by(unjudged, (e) => SOURCE_LABEL[e.source] ?? e.source)})` : ""}`;
}

/** what the Data quality page shows by default: every flagged layer, then the first few others */
export function shownLayerRows(list: readonly LayerHealthEntry[], all: boolean, head = 8): LayerHealthEntry[] {
  if (all) return [...list];
  const flagged = list.filter((e) => e.alarm);
  return [...flagged, ...list.filter((e) => !e.alarm).slice(0, Math.max(0, head - flagged.length))];
}
