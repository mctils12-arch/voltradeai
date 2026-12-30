// What the Wikipedia attention page (#/data/wiki-attention-signal) says about a
// company and about the whole list. A company without enough earlier days has
// no normal to compare with, so it is never called normal.

export interface AttentionRow {
  latest_date: string | null;
  baseline_days: number;
  z_score: number | null;
  spike: boolean;
}
/** The server's own minimum (server/wikiAttentionSignal.ts MIN_BASELINE_DAYS), used when an answer leaves it out. */
export const MIN_DAYS_DEFAULT = 20;

export type AttentionStatus = "unusual" | "normal" | "too few days" | "no data" | "no score";

export function attentionStatus(r: AttentionRow, minDays: number): AttentionStatus {
  if (!r.latest_date) return "no data";
  if (r.baseline_days < minDays) return "too few days";
  if (r.z_score == null) return "no score"; // the views never changed, so nothing can be far from normal
  return r.spike ? "unusual" : "normal";
}

/** The score, or a dash where there are too few days for one to mean anything. */
export function scoreText(r: AttentionRow, minDays: number): string {
  const s = attentionStatus(r, minDays);
  return r.z_score != null && (s === "unusual" || s === "normal") ? r.z_score.toFixed(2) : "—";
}

/** The sentence under the title. It counts only companies that have a score. */
export function attentionHeadline(rows: readonly AttentionRow[], minDays: number): string {
  const has = (r: AttentionRow) => { const s = attentionStatus(r, minDays); return s === "unusual" || s === "normal"; };
  const scored = rows.filter(has);
  if (!scored.length) {
    return rows.some((r) => r.latest_date)
      ? `No company has a score yet, because each one needs at least ${minDays} days of page views.`
      : "We hold no page views right now, so no company has a score.";
  }
  const unusual = scored.filter((r) => r.spike).length;
  const newest = scored.reduce((d, r) => ((r.latest_date ?? "") > d ? r.latest_date ?? "" : d), "");
  const who = scored.length === rows.length ? `${rows.length} companies` : `the ${scored.length} companies that have a score`;
  return `${unusual} of ${who} ${unusual === 1 ? "is" : "are"} being read about far more than usual, as of ${newest}.`;
}
