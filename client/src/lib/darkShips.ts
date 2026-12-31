// What the Dark ships page (pages/darkShips.tsx) shows of GET /api/data/shadowstats (server/shadowFleet.ts).

export interface DarkShipStats {
  warming_up?: boolean;
  window_hours: number;
  vessels_seen: number;
  gap_events: number;
  identity_candidates: number;
  loiter_events: number;
  loiter_by_zone?: Record<string, number>;
  zones?: Array<{ id: string; name: string }>;
  generated_at?: string;
}

/** The figures, each with the rule it was counted by (the server's own thresholds). */
export function darkShipCounts(d: DarkShipStats): Array<{ label: string; note: string; value: number }> {
  return [
    { label: "Ships seen", note: "every ship that reported a position", value: d.vessels_seen ?? 0 },
    { label: "Went silent", note: "no report for 6 hours or more, then back at least 100 km away", value: d.gap_events ?? 0 },
    { label: "Possible change of identity", note: "one name under two ship numbers, or a new number where another had just vanished", value: d.identity_candidates ?? 0 },
    { label: "Loitering", note: "under 2 knots for 4 hours or more in an area known for ship-to-ship transfers", value: d.loiter_events ?? 0 },
  ];
}

/** Every watched area, busiest first; an area with none is listed with 0. */
export function zoneRows(d: DarkShipStats): Array<{ id: string; name: string; ships: number }> {
  const by = d.loiter_by_zone ?? {};
  const names = new Map((d.zones ?? []).map((z) => [z.id, z.name]));
  for (const id of Object.keys(by)) if (!names.has(id)) names.set(id, id);
  return Array.from(names, ([id, name]) => ({ id, name, ships: by[id] ?? 0 }))
    .sort((a, b) => b.ships - a.ships || a.name.localeCompare(b.name));
}
