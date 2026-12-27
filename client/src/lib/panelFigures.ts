// Figures the Trade panels print (2026-12-27), pure so node --test covers them.
// One rule for all of them: a figure nobody sent is "n/a", never a zero.

/** A percentage, or "n/a" when the source did not give one. */
export function pctOrNa(v: number | null | undefined, digits = 2): string {
  return v == null || !Number.isFinite(v) ? "n/a" : `${v.toFixed(digits)}%`;
}

/** A contribution in basis points with exactly one sign: "+12 bps", "-12 bps", "0 bps". */
export function signedBps(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "n/a";
  const bps = Math.round(v * 10_000);
  if (bps === 0) return "0 bps";
  return `${bps > 0 ? "+" : "-"}${Math.abs(bps)} bps`;
}

/** The holdings that raised the fund's return most, and the ones that lowered
 *  it most. A holding is never listed on the side its sign contradicts. */
export function topAndDrags<T extends { contrib?: number | null }>(holdings: T[], n = 3): { top: T[]; drags: T[] } {
  const c = (h: T) => h.contrib ?? 0;
  return {
    top: holdings.filter((h) => c(h) > 0).sort((a, b) => c(b) - c(a)).slice(0, n),
    drags: holdings.filter((h) => c(h) < 0).sort((a, b) => c(a) - c(b)).slice(0, n),
  };
}

/** Signal name whose colour fits a squeeze level (InsightsView signalColor):
 *  high is the warning red, moderate the amber one, low and unknown are grey. */
export function squeezeTone(level: string | null | undefined): "bearish" | "greed" | "neutral" {
  return level === "high" ? "bearish" : level === "moderate" ? "greed" : "neutral";
}

export interface WatchQuote { price: number | null; change: number | null }

/** Last price and percent change from a provider snapshot; null when the
 *  snapshot does not carry the figure. */
export function watchQuote(snap: unknown): WatchQuote {
  const close = (bar: unknown): number | null => {
    const c = bar && typeof bar === "object" ? (bar as { c?: unknown }).c : null;
    return typeof c === "number" && Number.isFinite(c) && c > 0 ? c : null;
  };
  const s = (snap && typeof snap === "object" ? snap : {}) as { dailyBar?: unknown; prevDailyBar?: unknown };
  const price = close(s.dailyBar);
  const prev = close(s.prevDailyBar);
  return { price, change: price !== null && prev !== null ? ((price - prev) / prev) * 100 : null };
}
