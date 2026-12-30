// layerContractView.ts — the layer panel's reading of each layer's freshness
// contract (server/layerContract.ts, served on GET /api/data/layers as
// `contract`). Pure: what the chip says and how loud it is.
//
// Rule (owner directive 2026-12-15, "nothing pretends to be live when it
// isn't"): a layer whose source is late, stale or has no record says so on its
// own row, with its age, and its row is dimmed. Every live layer is judged
// (2026-12-30: also the ones the browser reads itself, server/liveFeeds.ts); the
// base map and what the page works out have no feed, and their row says that.

export type LayerVerdict = "fresh" | "late" | "stale" | "dead" | "idle" | "event" | "session" | "off" | "unjudged" | "base" | "planned";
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
 *  It is the row's ONE freshness chip (2026-12-16: the older streams-inventory
 *  age chip, a second ruler, was removed), so a calm verdict shows its age too. */
export function contractChip(c: LayerContractLite | null | undefined): ContractChip | null {
  if (!c || c.status === "unjudged") return null;
  const age = fmtAgeH(c.age_h);
  const title = c.note;
  switch (c.status) {
    case "dead": return { text: "no data", tone: "alarm", title };
    case "stale": return { text: age ? `stale · ${age} old` : "stale", tone: "alarm", title };
    case "late": return { text: age ? `late · ${age} old` : "late", tone: "warn", title };
    case "fresh": return { text: age ? `${age} old` : c.row?.startsWith("feed:") ? "source answers" : "fresh", tone: "ok", title };
    case "base": return { text: "no live feed", tone: "quiet", title };
    case "off": return { text: "out of season", tone: "quiet", title };
    case "event": return { text: age ? `last event ${age} ago` : "on events", tone: "quiet", title };
    case "session": return { text: age ? `built ${age} ago` : "session-built", tone: "quiet", title };
    case "idle": return null;
    default: return null;
  }
}

/** One row of GET /api/data/freshness `layers` (server/layerContract.ts layerHealthList). */
export interface LayerHealthEntry extends LayerContractLite { id: string; name: string }

export const SOURCE_LABEL: Record<string, string> = {
  row: "judged by the server", client: "fetched by the browser", "server-live": "served live, no record yet",
  static: "bundled reference", base: "base map or worked out in the page", planned: "not on the map yet",
};
/** what feeds a layer, for the Data quality list: the table row's name, or plain words where no archive keeps it */
export const fedBy = (l: Pick<LayerContractLite, "row" | "source">): string =>
  l.row?.startsWith("feed:") ? "read live from its source" : l.row ?? SOURCE_LABEL[l.source] ?? l.source;

/** "304 layers: 3 flagged (2 stale, 1 no data) · 295 judged current or quiet by design · 6 with no feed (5 base map …, 1 not on the map yet)" */
export function layerHealthSummary(list: readonly LayerHealthEntry[]): string {
  const flagged = list.filter((e) => e.alarm);
  const judged = list.filter((e) => !["unjudged", "base", "planned"].includes(e.status) && !e.alarm);
  const unjudged = list.filter((e) => e.status === "unjudged"), feedless = list.filter((e) => e.status === "base" || e.status === "planned");
  const by = (xs: readonly LayerHealthEntry[], key: (e: LayerHealthEntry) => string) => {
    const m = new Map<string, number>();
    for (const e of xs) m.set(key(e), (m.get(key(e)) ?? 0) + 1);
    return [...m].map(([k, n]) => `${n} ${k}`).join(", ");
  };
  const lab = (s: string) => (s === "dead" ? "no data" : s);
  return `${list.length} layers: ${flagged.length} flagged${flagged.length ? ` (${by(flagged, (e) => lab(e.status))})` : ""}` +
    ` · ${judged.length} judged current or quiet by design` +
    (feedless.length ? ` · ${feedless.length} with no feed (${by(feedless, (e) => SOURCE_LABEL[e.source] ?? e.source)})` : "") +
    (unjudged.length || !feedless.length ? ` · ${unjudged.length} the server cannot judge${unjudged.length ? ` (${by(unjudged, (e) => SOURCE_LABEL[e.source] ?? e.source)})` : ""}` : "");
}

/** what the Data quality page shows by default: every flagged layer, then the first few others */
export function shownLayerRows(list: readonly LayerHealthEntry[], all: boolean, head = 8): LayerHealthEntry[] {
  if (all) return [...list];
  const flagged = list.filter((e) => e.alarm);
  return [...flagged, ...list.filter((e) => !e.alarm).slice(0, Math.max(0, head - flagged.length))];
}
