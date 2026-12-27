// Colour of a verdict: by direction, not by the word "buy". AVOID and BUY PUTS
// were painted green because one place coloured everything but WAIT green and
// another matched "buy" (site review 2026-12-27).
export type VerdictTone = "up" | "down" | "flat";

export function verdictTone(action: string | null | undefined): VerdictTone {
  const a = (action ?? "").toUpperCase();
  if (/\bAVOID\b|\bBUY PUTS?\b/.test(a)) return "down";
  return /\bBUY\b/.test(a) ? "up" : "flat";
}

/** Yahoo writes analyst ratings as strong_buy, underperform and so on. */
export function analystRating(key: string | null | undefined): { label: string; tone: VerdictTone } {
  const k = (key ?? "").replace(/[_\s-]/g, "").toLowerCase();
  const known: Record<string, [string, VerdictTone]> = {
    strongbuy: ["Strong buy", "up"], buy: ["Buy", "up"], outperform: ["Outperform", "up"], overweight: ["Overweight", "up"],
    hold: ["Hold", "flat"], neutral: ["Neutral", "flat"],
    underperform: ["Underperform", "down"], underweight: ["Underweight", "down"], sell: ["Sell", "down"], strongsell: ["Strong sell", "down"],
    none: ["No rating", "flat"], "": ["No rating", "flat"],
  };
  const hit = known[k];
  return hit ? { label: hit[0], tone: hit[1] } : { label: String(key), tone: "flat" };
}
