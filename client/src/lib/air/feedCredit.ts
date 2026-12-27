// feedCredit.ts — the on-map credit of the aircraft now drawn (2026-12-27).
//
// FlyItalyADSB's licence (CC BY-SA 4.0) asks for its credit, with a link, where
// people see the data. Its aircraft are only sometimes on the map (its region,
// and only once its key is set on the server), so the credit cannot be a fixed
// string: the aircraft source carries it while at least one drawn row came from
// that provider, and MapLibre's attribution control (the small "i") shows it.
import { onScreenAttribution } from "../credits";

/** provider key (the row's `provider`) → its line in datacore/attributions.json */
const PROVIDER_CREDITS: Record<string, string> = {
  flyitalyadsb: "Flight data: FlyItalyADSB (flyitalyadsb.com), CC BY-SA 4.0",
  // its agreement asks that people are told what it must not be used for
  usreports: "US en-route position reports. Not for navigation or flight safety.",
};

/** The credit the rows of one payload ask for on the map; undefined = none. */
export function feedCredit(rows: readonly unknown[] | null | undefined): string | undefined {
  if (!Array.isArray(rows)) return undefined;
  const lines = new Set<string>();
  for (const r of rows) {
    const line = PROVIDER_CREDITS[String((r as { provider?: unknown } | null)?.provider ?? "")];
    if (line) lines.add(line);
  }
  return lines.size ? onScreenAttribution(Array.from(lines).join(" · ")) : undefined;
}

/** Put it on the live source, in the same turn as its setData: the control
 *  re-reads each source's attribution on the data event that follows, which
 *  fires once the map's worker has answered. */
export function applyFeedCredit(source: { attribution?: string }, rows: readonly unknown[] | null | undefined): void {
  source.attribution = feedCredit(rows);
}
