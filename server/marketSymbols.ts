// Stock symbols between the site and the market-data provider (2026-12-27).
//
// People write class shares as BRK-B or BRK.B; the provider only knows BRK.B.
// It also refuses a WHOLE snapshot request when one symbol in it is unknown,
// so one odd name in a watchlist used to blank every price in it. This module
// holds the shared symbol check, the dash-to-dot mapping, and a snapshot read
// that leaves out the refused symbol and keeps the rest. Pure: the caller
// passes the function that talks to the provider.
import { alpacaErrorBody } from "./alpacaFeed";

const SYMBOL = /^[A-Z][A-Z0-9.\-]{0,9}$/;

/** Upper-cased symbol, or null when it is not shaped like one (same rule as
 *  the client's lib/activeTicker.ts). */
export function normalizeSymbol(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const s = raw.trim().toUpperCase();
  return SYMBOL.test(s) ? s : null;
}

/** BRK-B to BRK.B. Only a single class letter after the dash is mapped. */
export function toProviderSymbol(symbol: string): string {
  return symbol.replace(/^([A-Z]+)-([A-Z])$/, "$1.$2");
}

/** The usable symbols of a comma-separated list: badly shaped entries are
 *  dropped, repeats removed, and the list is capped. */
export function parseSymbolList(raw: unknown, max = 200): string[] {
  if (typeof raw !== "string") return [];
  const seen = new Set<string>();
  for (const part of raw.split(",")) {
    const s = normalizeSymbol(part);
    if (s) seen.add(s);
    if (seen.size >= max) break;
  }
  return Array.from(seen);
}

export type Snapshots = Record<string, Record<string, unknown>>;
export type SnapshotRead = { data: Snapshots; error: null } | { data: null; error: string };

/** Snapshots for `symbols`, keyed the way the caller wrote them. When the
 *  provider refuses a request because of a symbol, that symbol is left out and
 *  the rest is asked again; when the refusal names none, the list is halved.
 *  `maxCalls` bounds the extra requests. Any other refusal is an error. */
export async function loadSnapshots(
  symbols: string[],
  fetchBatch: (providerSymbols: string) => Promise<{ status: number; json(): Promise<unknown> }>,
  maxCalls = 12,
): Promise<SnapshotRead> {
  const loaded: Snapshots = {};
  const queue: string[][] = [Array.from(new Set(symbols.map(toProviderSymbol)))];
  for (let calls = 0; queue.length > 0 && calls < maxCalls; calls++) {
    const batch = queue.shift() as string[];
    const res = await fetchBatch(batch.join(","));
    const body = await res.json();
    const refusal = alpacaErrorBody(res.status, body);
    if (refusal === null) {
      for (const [sym, snap] of Object.entries((body ?? {}) as Record<string, unknown>)) {
        if (snap && typeof snap === "object") loaded[sym] = snap as Record<string, unknown>;
      }
      continue;
    }
    if (!/symbol/i.test(refusal)) return { data: null, error: refusal };
    // Symbols go up in capitals, so only capitalised words can name one.
    const named = refusal.match(/[A-Z][A-Z0-9.\-]*/g)?.filter((w) => batch.includes(w)) ?? [];
    if (named.length > 0) {
      const rest = batch.filter((s) => !named.includes(s));
      if (rest.length > 0) queue.push(rest);
    } else if (batch.length > 1) {
      const mid = Math.ceil(batch.length / 2);
      queue.push(batch.slice(0, mid), batch.slice(mid));
    }
  }
  const data: Snapshots = {};
  for (const s of symbols) {
    const snap = loaded[toProviderSymbol(s)];
    if (snap) data[s] = snap;
  }
  return { data, error: null };
}
