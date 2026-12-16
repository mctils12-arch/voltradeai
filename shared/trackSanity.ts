// TRACK SANITY (2026-12-16, owner report "SHIP TRACKS ZIGZAG": a cargo ship's
// past track in a channel zigzagged back and forth, which no ship can do).
//
// Shared and PURE: no I/O, no clock reads. The server runs it on a vessel's
// archived track before the track leaves /api/data/track/vessels/:mmsi and on
// each vessel of the Time Machine's vessel window, so every reader (the ship
// card's trail, the card's "Replay this voyage", the replay curtains) gets the
// same cleaned track. The client imports the types.
//
// ROOT CAUSE (reproduced on production 2026-12-16, see
// server/trackSanity.test.ts and server/__fixtures__/vessel_zigzag/ for the
// captured tracks): the vessel archive
// keys a track by MMSI alone, and an MMSI is not unique in practice — two
// transmitters can broadcast the same number (a cloned or mis-programmed
// unit, a default MMSI left in a new radio). Both feed the one in-memory
// latest-position map, so the 60 s archive tick records whichever transmitter
// was heard last. The archived track then alternates between two ships, and
// the card drew one line through both: e.g. MMSI 210017000 alternated between
// a berth at Helsinki (60.21N 25.19E) and the Kiel Canal (54.36N 9.85E), an
// implied 1,734 kn; MMSI 268268603 between the Gulf of Finland and a point
// 400 km inland, 405 to 1,221 kn. Every point of such a track is a real
// broadcast; the error was joining them. Also handled here: rows out of time
// order, the same fix recorded twice, and single glitched fixes. A smaller
// contributor is fixed where it happens (server/vesselTrackSanity.ts
// newerVesselFix): the Digitraffic poll wrote its fix (about 80 s old when
// polled) over a newer aisstream fix of the same ship, so the archive could
// record an older position after a newer one.
//
// WHAT IT DOES, in order:
//   1. drops rows without a finite, in-range position or time (never guessed);
//   2. sorts by time (stable);
//   3. drops exact duplicates (same second, same position);
//   4. splits the rest into segments that a single vessel could have sailed:
//      a fix joins the segment whose last fix it can be reached from without
//      exceeding the vessel's speed cap (the closest one if several can), and
//      otherwise starts a new segment. The cap is per AIS ship type
//      (vesselSpeedCapKn below). Two allowances keep real tracks whole: a
//      small distance (GPS scatter at anchor) is always reachable, and the
//      time between two fixes is padded by TIME_SLACK_SEC because archive rows
//      carry the time they were RECORDED, which can trail the broadcast by up
//      to the archive tick plus the feed's own delay;
//   5. the MAIN segment is the newest one with at least MIN_SEGMENT_POINTS
//      fixes (the transmitter whose position the map shows now); every other
//      segment of that size is ANOTHER TRANSMITTER on this MMSI, returned
//      separately and never joined to the main line; smaller segments are
//      isolated impossible jumps and are dropped (counted).
//
// LIMITS (stated, not hidden): two transmitters close enough together that a
// single ship could cover the distance between consecutive fixes cannot be
// told apart by position alone, and stay one track. The cap is a physical
// upper bound for the class, not the ship's own maximum, so a fast ship's
// small glitch below the cap is not removed.

export interface TrackFix { t: number; la: number; lo: number }

/** AIS ship-type code (ITU-R M.1371-5, Table 53 "Identifiers to be used by
 *  ships to report their type") -> the highest speed over ground (knots) we
 *  accept as physically possible between two fixes of that class. Each cap is
 *  a generous physical bound with margin, not a typical speed:
 *   - cargo 70-79: the fastest container ships are designed for ~25-27 kn
 *     (large container ships' service speeds are 20-25 kn) -> 35;
 *   - tanker 80-89: service speeds ~13-17 kn -> 30;
 *   - passenger 60-69: includes fast ferries; the fastest ferry in service,
 *     Buquebus's HSC Francisco, ~58 kn -> 60;
 *   - high-speed craft 40-49: same bound as the fastest ferry plus margin -> 70;
 *   - wing-in-ground 20-29: ekranoplans exceed 200 kn -> 300;
 *   - fishing 30 -> 30; towing 31-32 / tug 52 -> 25; dredging 33 -> 25;
 *     diving 34 -> 30; military 35 / law enforcement 55 -> 60;
 *     sailing 36 -> 60 (foiling racing yachts pass 50 kn);
 *     pleasure craft 37 -> 70 (powerboats); pilot 50 -> 45; SAR 51 -> 50;
 *     port tender 53 -> 35; anti-pollution 54 -> 30; medical 58 -> 50;
 *     noncombatant 59 -> 40;
 *   - unknown / not broadcast / 90-99 "other": UNKNOWN_CAP_KN = 80, below
 *     the AIS SOG field's own ceiling of 102.2 kn (102.3 = not available).
 *  The jumps this filter exists for are hundreds to thousands of knots. */
export const UNKNOWN_CAP_KN = 80;
const TYPE_CAPS: Array<[number, number, number]> = [
  [20, 29, 300], [30, 30, 30], [31, 32, 25], [33, 33, 25], [34, 34, 30], [35, 35, 60],
  [36, 36, 60], [37, 37, 70], [40, 49, 70], [50, 50, 45], [51, 51, 50], [52, 52, 25],
  [53, 53, 35], [54, 54, 30], [55, 55, 60], [58, 58, 50], [59, 59, 40], [60, 69, 60],
  [70, 79, 35], [80, 89, 30],
];
export function vesselSpeedCapKn(shiptype: number | null | undefined): number {
  if (typeof shiptype !== "number" || !Number.isFinite(shiptype)) return UNKNOWN_CAP_KN;
  for (const [a, b, kn] of TYPE_CAPS) if (shiptype >= a && shiptype <= b) return kn;
  return UNKNOWN_CAP_KN;
}

/** a move this short is always possible (GPS scatter of a ship at anchor or berth) */
export const GRACE_KM = 0.5;
/** padding on the time between two fixes: an archive row's time is when it was
 *  recorded (60 s tick, fixes up to 5 min old are still recorded) */
export const TIME_SLACK_SEC = 300;
/** a segment this long is another transmitter; shorter ones are dropped glitches */
export const MIN_SEGMENT_POINTS = 3;

export function haversineKm(aLa: number, aLo: number, bLa: number, bLo: number): number {
  const R = 6371.0088, r = Math.PI / 180;
  const dLa = (bLa - aLa) * r, dLo = (bLo - aLo) * r;
  const s = Math.sin(dLa / 2) ** 2 + Math.cos(aLa * r) * Math.cos(bLa * r) * Math.sin(dLo / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(s)));
}

export interface TrackSanityOptions {
  capKn: number;
  graceKm?: number;
  slackSec?: number;
  minSegmentPoints?: number;
}

export interface TrackSanityResult<T extends TrackFix> {
  /** the main transmitter's track, time-ordered, safe to draw as one line */
  points: T[];
  /** other transmitters on the same id: each its own time-ordered segment, never joined to `points` */
  others: T[][];
  dropped: { invalid: number; duplicate: number; jump: number };
  capKn: number;
  /** true when at least one other transmitter segment was found */
  collision: boolean;
  /** the other segments' fixes fall between the main track's first and last fix (heard at the same time) */
  interleaved: boolean;
}

const fin = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

export function sanitizeTrack<T extends TrackFix>(input: readonly T[], opts: TrackSanityOptions): TrackSanityResult<T> {
  const capKn = opts.capKn > 0 ? opts.capKn : UNKNOWN_CAP_KN;
  const grace = opts.graceKm ?? GRACE_KM;
  const slack = opts.slackSec ?? TIME_SLACK_SEC;
  const minSeg = Math.max(1, opts.minSegmentPoints ?? MIN_SEGMENT_POINTS);
  const dropped = { invalid: 0, duplicate: 0, jump: 0 };

  // 1. valid rows only
  const valid: T[] = [];
  for (const p of Array.isArray(input) ? input : []) {
    if (p && fin(p.t) && fin(p.la) && fin(p.lo) && Math.abs(p.la) <= 90 && Math.abs(p.lo) <= 180) valid.push(p);
    else dropped.invalid += 1;
  }
  // 2. time order (Array.prototype.sort is stable)
  const sorted = valid.slice().sort((a, b) => a.t - b.t);

  // 3. exact duplicates (same second, same position)
  const clean: T[] = [];
  for (const p of sorted) {
    const prev = clean[clean.length - 1];
    if (prev && prev.t === p.t && prev.la === p.la && prev.lo === p.lo) { dropped.duplicate += 1; continue; }
    clean.push(p);
  }

  // 4. segments a single vessel could have sailed
  const segs: T[][] = [];
  for (const p of clean) {
    let best = -1, bestKm = Infinity;
    for (let s = 0; s < segs.length; s++) {
      const last = segs[s][segs[s].length - 1];
      const km = haversineKm(last.la, last.lo, p.la, p.lo);
      const hours = (Math.max(0, p.t - last.t) + slack) / 3600;
      const ok = km <= grace || km / 1.852 / hours <= capKn;
      if (ok && km < bestKm) { best = s; bestKm = km; }
    }
    if (best >= 0) segs[best].push(p); else segs.push([p]);
  }

  // 5. main = newest segment long enough to be a transmitter (else the longest)
  const lastT = (s: T[]) => s[s.length - 1].t;
  const big = segs.filter((s) => s.length >= minSeg);
  let main: T[] = [];
  if (big.length) main = big.reduce((a, b) => (lastT(b) > lastT(a) ? b : a));
  else if (segs.length) main = segs.reduce((a, b) => (b.length > a.length || (b.length === a.length && lastT(b) > lastT(a)) ? b : a));
  const others = segs.filter((s) => s !== main && s.length >= minSeg);
  for (const s of segs) if (s !== main && s.length < minSeg) dropped.jump += s.length;
  const t0 = main.length ? main[0].t : 0, t1 = main.length ? lastT(main) : 0;
  const interleaved = others.some((s) => s.some((p) => p.t > t0 && p.t < t1));
  return { points: main, others, dropped, capKn, collision: others.length > 0, interleaved };
}

/** The card's plain-words line for a sanitized track; null when nothing was changed. */
export function trackSanityNote(r: Pick<TrackSanityResult<TrackFix>, "others" | "dropped" | "capKn" | "interleaved">): string | null {
  const parts: string[] = [];
  if (r.others.length) {
    const n = r.others.reduce((s, o) => s + o.length, 0);
    parts.push(r.interleaved
      ? `Two transmitters report this MMSI: ${n} positions from ${r.others.length === 1 ? "another transmitter are" : `${r.others.length} other transmitters are`} drawn separately, not joined to this ship's track`
      : `${n} earlier positions under this MMSI cannot be the same ship (an impossible jump): drawn separately, not joined`);
  }
  if (r.dropped.jump) parts.push(`${r.dropped.jump} position${r.dropped.jump === 1 ? "" : "s"} dropped: an impossible jump (faster than ${r.capKn} kn, the limit for this ship type)`);
  return parts.length ? parts.join(". ") + "." : null;
}
