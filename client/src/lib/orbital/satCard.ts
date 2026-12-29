// The satellite card's words, in one place and free of the page: written at the
// tap and again every second while the card is open (lib/liveCard.ts), so
// height and speed are this second's, the unit and time settings apply at once,
// and type, owner and launch date appear when their list has downloaded.
//
// PLAIN FIRST. What most readers ask (how high, how fast, whose, launched when)
// is in the boxes and rows. The published orbit figures, which only a reader
// who works with orbits needs, sit under "Technical" with what they mean.
//
// Height and speed are worked out from the published orbit (SGP4, and the
// speed that goes with that height), never measured; the card says so.
//
// Hermetic: `npx tsx --test client/src/lib/orbital/satCard.test.ts`.

import type { CardFace, CardRow } from '../liveCard.js';
import { satDesignFor, satDesignLabel, satSizeText, type SatDesign } from '../models/satDesigns.js';
import { resolveOperator, type ResolvedOperator } from './entityJoin.js';
import { nameStemForOperator, satelliteIdentityLines, typeWord } from './identity.js';
import { classFormNamed, formLabel, type FormKind } from './model3d.js';
import { ownerName } from './owners.js';
import { epochAgeDays } from './propagate.js';
import { apsidesKm, orbitalSpeedKmh, periodMinutes } from './satDerived.js';
import { isStationComplex } from './satFind.js';
import { fmtAge } from './spaceJunk.js';
import type { GpRecord, SatcatRecord } from './tle.js';
import { fmtDateTime } from '../timeDisplay.js';
import { fmtKm, fmtKmh, splitUnit } from '../units.js';

export interface SatCardNow {
  /** height this second, null when its orbit gives no position */
  altKm: number | null;
  /** LEO / MEO / GEO, null with no position */
  orbitClass: string | null;
  nowMs: number;
  /** the camera and the orbit line are on it */
  followed: boolean;
  sc: SatcatRecord | null;
  catalog: 'loading' | 'ready' | 'error';
}

/** its operator: the owner code first, then the constellation its name says; null = not known, never guessed */
function operatorOf(g: GpRecord, sc: SatcatRecord): ResolvedOperator | null {
  return resolveOperator(sc.owner, sc.country) ?? resolveOperator(nameStemForOperator(g.name ?? sc.name), sc.country);
}

/** the shape drawn for it: its own design where we have one, else its class's form */
export function satShape(g: GpRecord, sc: SatcatRecord, altKm: number | null): { design: SatDesign | null; form: FormKind; words: string } {
  const name = g.name ?? sc.name;
  const design = satDesignFor({ name, objectType: sc.objectType, rcsSize: sc.rcsSize, altKm });
  const form = classFormNamed(sc.objectType, sc.rcsSize, name);
  return { design, form, words: design ? satDesignLabel(design, name) : formLabel(form) };
}

const ORBIT_WORDS: Record<string, string> = { LEO: 'Low orbit', MEO: 'Medium orbit', GEO: 'High orbit' };
const row = (label: string, value: string | null | undefined): CardRow | null => (value ? { label, value } : null);
const rows = (list: (CardRow | null)[]): CardRow[] => list.filter((r): r is CardRow => r !== null);
const deg = (v: number | null, digits: number) => (v != null ? `${v.toFixed(digits)}°` : null);

export function satCardFace(g: GpRecord, now: SatCardNow): Required<CardFace> {
  const { sc } = now;
  const op = sc ? operatorOf(g, sc) : null;
  const aps = apsidesKm(g.meanMotion, g.ecc), per = periodMinutes(g.meanMotion);
  const kmh = now.altKm != null ? orbitalSpeedKmh(g.meanMotion, now.altKm) : null;
  const alt = now.altKm != null ? splitUnit(fmtKm(now.altKm)) : { num: '—', unit: null };
  const spd = kmh != null ? splitUnit(fmtKmh(kmh)) : { num: '—', unit: null };
  const ageDays = epochAgeDays(g.epoch, now.nowMs);
  const owner = ownerName(sc?.owner);
  const design = sc ? satShape(g, sc, now.altKm).design : null;
  const kind = sc?.objectType === 'ROCKET BODY' || sc?.objectType === 'DEBRIS' ? typeWord(sc.objectType) : null;
  return {
    title: g.name || `Satellite ${g.noradId}`,
    subtitle: [
      kind ? kind[0].toUpperCase() + kind.slice(1) : null,
      now.orbitClass ? ORBIT_WORDS[now.orbitClass] ?? now.orbitClass : 'No position right now',
      op?.company ?? owner,
    ].filter(Boolean).join(' · '),
    stats: [
      { label: `Alt${alt.unit ? ` ${alt.unit}` : ''}`, value: alt.num },
      { label: `Spd${spd.unit ? ` ${spd.unit}` : ''}`, value: spd.num },
      { label: 'Incl', value: deg(g.inclination, 1) ?? '—' },
      { label: 'Orbit time, min', value: per != null ? per.toFixed(1) : '—' },
    ],
    facts: rows([
      row('Highest', aps ? fmtKm(aps.apogeeKm) : null),
      row('Lowest', aps ? fmtKm(aps.perigeeKm) : null),
      row('Real size', design ? satSizeText(design) : null),
      row('Launch date', sc?.launchDate),
      row('Owner', owner),
      row('Catalog no.', String(g.noradId)),
      row('Designator', sc?.intlDes),
    ]),
    technical: rows([
      row('Orbit data age', ageDays != null ? fmtAge(ageDays * 86_400_000) : null),
      row('Orbit measured', ageDays != null ? fmtDateTime(now.nowMs - ageDays * 86_400_000) : null),
      row('Orbits per day', g.meanMotion != null ? g.meanMotion.toFixed(4) : null),
      row('Eccentricity (0 = circle)', g.ecc != null ? g.ecc.toFixed(7) : null),
      row('Crosses the equator at (RAAN)', deg(g.raan, 4)),
      row('Lowest point at (arg. of perigee)', deg(g.argp, 4)),
      row('Place on the orbit (mean anomaly)', deg(g.meanAnomaly, 4)),
      row('Air drag term (B*)', g.bstar != null ? g.bstar.toExponential(4) : null),
    ]),
    body: [
      ...satelliteIdentityLines(sc, op, now.catalog),
      now.followed
        ? 'The camera stays on it as it moves. Drag to turn and tilt around it, all the way under it, with the real stars behind; pinch or scroll to zoom, two fingers (or right-drag) to slide it, double tap to centre. Tap anywhere off it (or "sat lock") to let go and be back on the ordinary map.'
        : null,
      now.followed ? 'The line is its real path for one full orbit. It stays until you clear the selection.' : null,
      now.altKm == null ? 'No position right now: its published orbit is incomplete or too old, or a group filter hides it. Nothing is followed.' : null,
      sc && now.followed ? `On the map in 3D: ${satShape(g, sc, now.altKm).words}.` : null,
      isStationComplex(g.name)
        ? 'One station, one object: its modules, listed separately in the catalog (UNITY, NAUKA and others), are this one entry. Visiting spacecraft stay separate.'
        : null,
      'Position, height and speed are worked out from its last measured orbit (CelesTrak, refreshed about every 6 h), not measured live; they drift as that orbit ages.',
    ].filter(Boolean).join('\n'),
  };
}
