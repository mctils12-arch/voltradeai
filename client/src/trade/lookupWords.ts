// What the Trade page's look-up box makes of what was typed, and the one line a
// screen reader hears when a look-up lands.
import { normalizeTicker } from "@/lib/activeTicker";

export const NOT_A_SYMBOL = "Type a symbol such as AAPL or BRK.B";

/** "$aapl" and " aapl " are AAPL; null for anything that is not a symbol. */
export function symbolFromInput(raw: string): string | null {
  return normalizeTicker(raw.trim().replace(/^\$\s*/, ""));
}

/** "" when there is nothing new to say: no symbol yet, or a failure, which has its own alert. */
export function lookupStatus(sym: string | null, loading: boolean, price: number | null): string {
  if (!sym) return "";
  if (price !== null && Number.isFinite(price)) return `${sym} loaded, $${price.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  return loading ? `Loading ${sym}` : "";
}
