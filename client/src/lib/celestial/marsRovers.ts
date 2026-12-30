// marsRovers: Perseverance and Curiosity still drive, so where they stand is asked for when somebody goes to space: our
// server hands on NASA's own newest place (server/marsRovers.ts). Until it answers, and whenever it cannot, they stand at
// the place typed into marsMissions.ts, whose day the card names. An older answer than that is never taken.
import { MARS_SET } from "./marsCraft.ts";
import { MARS_SITES } from "./marsMissions.ts";
import { KM_PER_MI } from "../units.ts";

interface Place { lat: number; lon: number; yaw: number | null; sol: number; date: string; drivenKm: number | null }

/** Moves the rovers to where NASA has them; true when one of them moved. */
export function placeRovers(got: unknown): boolean {
  let moved = false;
  for (const id of ["perseverance", "curiosity"]) {
    const p = (got as Record<string, Place | null | undefined> | null)?.[id], site = MARS_SITES.find((s) => s.id === id), craft = MARS_SET.spots.find((c) => c.site === id);
    if (!p || !site?.asOf || !craft || !Number.isFinite(p.lat) || !Number.isFinite(p.lon) || !(p.sol > site.asOf.sol)) continue;
    site.lat = craft.lat = p.lat;
    site.lon = craft.lon = p.lon;
    site.asOf = { sol: p.sol, date: p.date };
    if (p.yaw !== null && Number.isFinite(p.yaw)) craft.face = p.yaw;
    if (p.drivenKm) site.status = site.status.replace(/[\d.]+ miles \([\d.]+ km\)/, `${(p.drivenKm / KM_PER_MI).toFixed(1)} miles (${p.drivenKm.toFixed(1)} km)`);
    moved = true;
  }
  return moved;
}

/** Asks once and places them. Never throws: without an answer everything stays as it was. */
export async function freshRovers(ask: typeof fetch = fetch): Promise<boolean> {
  try {
    const r = await ask("/api/data/mars/rovers");
    return r.ok && placeRovers(await r.json());
  } catch { return false; }   // offline or signed out: the places in the code stand
}
