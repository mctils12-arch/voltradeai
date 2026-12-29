// WHAT THE CARD SAYS OF A PLANE ON THE GROUND (seen on the owner's own picture, 2026-12-28: an A321 rolling out in
// Charlotte read ALT MSL 0 ft, VERT SPD -3746 fpm). A plane on the ground sends no height, and our feeds and archive
// keep that as 0; its height above the sea is the field's, 748 ft there. The last rate of descent belongs to the flight.
export interface Readout { mslM: number; aglM: number | null; vsFpm: number | null; ground: boolean }

/** Pure. `altM` NaN = no height known; `groundM` null = the ground there is not known yet. */
export function readout(o: { altM: number; groundM: number | null; vsFpm: number | null; onGround: boolean }): Readout {
  // exactly 0 is the ground mark of the recorded track; a real height near the sea is never exactly 0 in meters for long
  const ground = o.onGround || o.altM === 0;
  if (ground) return { mslM: o.groundM ?? NaN, aglM: 0, vsFpm: 0, ground };
  return { mslM: o.altM, aglM: Number.isNaN(o.altM) || o.groundM == null ? null : Math.max(0, o.altM - o.groundM), vsFpm: o.vsFpm, ground };
}
