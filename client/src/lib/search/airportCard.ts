// The card a picked airport opens: its weather report when the server holds
// one, else the airport's FAA card (runways, rates and any delay program come
// from that card's own reads). Nothing is said about delays here: with no
// report from the FAA the card shows no delay figures, never "no delays".
//
// Hermetic: `npx tsx --test client/src/lib/search/airportCard.test.ts`.

import type { AirportWxDetail } from "../airportWx";
import type { AirportCoord } from "../faaAirports";

/** how near the map goes to a picked airport */
export const AIRPORT_ZOOM = 10;

/** airports whose weather station does not carry the code people know them by */
const STATION: Readonly<Record<string, string>> = { FCA: "KGPI", YUM: "KNYL" };

export async function fetchAirportWx(code: string, opts: { fetchImpl?: typeof fetch; signal?: AbortSignal } = {}): Promise<AirportWxDetail | null> {
  const f = opts.fetchImpl ?? ((...a: Parameters<typeof fetch>) => fetch(...a));
  try {
    const r = await f(`/api/data/airport-wx/${encodeURIComponent(STATION[code] ?? code)}`, { signal: opts.signal });
    if (!r.ok) return null; // no station of that code reports
    const d = (await r.json()) as AirportWxDetail | null;
    return d?.id ? d : null;
  } catch (e) {
    if ((e as { name?: string } | null)?.name !== "AbortError") console.warn("[airport] weather not read:", e instanceof Error ? e.message : e);
    return null;
  }
}

export function airportOnlyCard(code: string, a: Pick<AirportCoord, "name" | "city" | "state">) {
  return {
    kind: "faaairport" as const,
    title: `${a.name} (${code})`,
    subtitle: `${a.city}, ${a.state}`,
    body: "No current weather report was found for this airport.",
    sourceTag: "FAA",
  };
}
