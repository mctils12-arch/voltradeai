// Space junk: the pure half of the space_junk layer (data rules and card
// words). No DOM, no WebGL, no clock, so all of it is unit-tested.
//
// THE DATA. CelesTrak's `active` group, the one the satellites layer reads, is
// working satellites only (2026-12-27: 17,004 rows, 17,002 of them payloads).
// Its GP query also searches by NAME, and the US catalogue names junk by rule:
// "... DEB" for a fragment, "... R/B" for a spent rocket body. Two searches give
// the public orbits of tracked junk with no account (2026-12-27: DEB 10,329
// rows, R/B 2,213; 12,505 pieces together, and the type read from the name
// agreed with SATCAT's type on every one of the 12,521 rows).
//
// WHAT IT CANNOT HOLD. Pieces too small for the radars (nobody has their
// orbits), catalogued pieces with no current public orbit, and dead satellites
// (catalogued as payloads; no bulk query returns them). Nothing is drawn to
// stand in for any of these.

import { CELESTRAK_ORIGIN, parseCsvLine, parseGpCsv, type GpRecord, type SatcatRecord } from './tle.js';
import { SAT_STRIDE } from './satBuffer.js';
import { apsidesKm, orbitalSpeedKmh, periodMinutes } from './satDerived.js';
import { epochAgeDays } from './propagate.js';
import { fmtKm, fmtKmh, fmtSquareMeters, splitUnit } from '../units.js';

export type JunkKind = 'debris' | 'stage';

/** A GP record plus what this layer reads from the same row. */
export interface JunkRecord extends GpRecord {
  kind: JunkKind;
  /** International designator ("1999-025AB"): launch year, launch of that year, piece. */
  intlDes: string | null;
}

/** The two name searches that make up the layer. */
export const JUNK_NAME_QUERIES = ['DEB', 'R/B'] as const;

/** CelesTrak refreshes orbits every 2 h and asks for no download that is not
 *  needed. Junk does not manoeuvre, so half-day-old elements still place a piece
 *  within a few km; the 1.9 MB list is read at most twice a day per visitor. */
export const JUNK_TTL_MS = 12 * 60 * 60_000;

/** Waits after a failed read. CelesTrak blocks addresses that keep asking after
 *  an error, so this backs off far more slowly than the shared default. */
export const JUNK_RETRY_MS = [60_000, 5 * 60_000, 15 * 60_000, 60 * 60_000];

export function junkUrl(name: string): string {
  return `${CELESTRAK_ORIGIN}/NORAD/elements/gp.php?NAME=${encodeURIComponent(name)}&FORMAT=csv`;
}

/** Type from the catalogue name; null = not junk (left out, never guessed).
 *  "X & Y R/B" is a payload that stayed on its stage and SATCAT lists it as a
 *  payload. "USA 40 R/B DEB" is a fragment OF a rocket body, so DEB is read first. */
export function junkKind(name: string | null | undefined): JunkKind | null {
  if (!name || name.includes(' & ')) return null;
  if (/\bDEB\b/.test(name)) return 'debris';
  if (name.includes('R/B')) return 'stage';
  return null;
}

/** One CSV answer -> junk records. A body that is not GP CSV gives []. */
export function parseJunkCsv(csv: string): JunkRecord[] {
  const gp = parseGpCsv(csv);
  if (!gp.length) return [];
  const lines = csv.split(/\r?\n/).filter((l) => l.trim() !== '');
  const header = parseCsvLine(lines[0]).map((h) => h.trim());
  const iId = header.indexOf('NORAD_CAT_ID');
  const iDes = header.indexOf('OBJECT_ID');
  const des = new Map<number, string>();
  if (iDes >= 0) {
    for (let i = 1; i < lines.length; i++) {
      const f = parseCsvLine(lines[i]);
      const d = f[iDes]?.trim();
      if (d) des.set(Number(f[iId]), d);
    }
  }
  const out: JunkRecord[] = [];
  for (const g of gp) {
    const kind = junkKind(g.name);
    if (kind) out.push({ ...g, kind, intlDes: des.get(g.noradId) ?? null });
  }
  return out;
}

/** Join the answers: one row per catalogue number, newest orbit wins. */
export function mergeJunk(lists: JunkRecord[][]): JunkRecord[] {
  const by = new Map<number, JunkRecord>();
  for (const list of lists) {
    for (const r of list) {
      const prev = by.get(r.noradId);
      if (!prev || (r.epoch ?? '') > (prev.epoch ?? '')) by.set(r.noradId, r);
    }
  }
  return Array.from(by.values());
}

type FetchText = (url: string) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

/** Read both searches, one after the other. Any answer but 200, or an empty
 *  one, throws: half a list must never pass for the whole one. */
export async function fetchJunk(fetchImpl: FetchText): Promise<JunkRecord[]> {
  const lists: JunkRecord[][] = [];
  for (const name of JUNK_NAME_QUERIES) {
    const res = await fetchImpl(junkUrl(name));
    if (!res.ok) throw new Error(`CelesTrak answered HTTP ${res.status} for ${name}`);
    const rows = parseJunkCsv(await res.text());
    if (!rows.length) throw new Error(`CelesTrak returned no orbits for ${name}`);
    lists.push(rows);
  }
  return mergeJunk(lists);
}

// ── drawing ────────────────────────────────────────────────────────────────

/** SatLayer picks a point's colour from the class slot (0 / 1 / 2). This layer
 *  colours by kind of junk instead of by orbit height. */
export const KIND_CODE: Record<JunkKind, number> = { debris: 0, stage: 1 };
/** SatLayer's glyphs: 2 = rocket body (capsule), 3 = debris (shard). */
const SHAPE_CODE: Record<JunkKind, number> = { debris: 3, stage: 2 };

/** Put the kind into the class slot, in place. The skip marker is left alone:
 *  a piece with no position stays undrawn. */
export function colorByKind(buf: Float32Array, recs: readonly JunkRecord[]): Float32Array {
  const n = Math.min(recs.length, Math.floor(buf.length / SAT_STRIDE));
  for (let i = 0; i < n; i++) {
    const at = i * SAT_STRIDE + 3;
    if (buf[at] >= 0) buf[at] = KIND_CODE[recs[i].kind];
  }
  return buf;
}

export function junkShapes(recs: readonly JunkRecord[]): Float32Array {
  return Float32Array.from(recs, (r) => SHAPE_CODE[r.kind]);
}

export function countKinds(recs: readonly JunkRecord[]): Record<JunkKind, number> {
  const c = { debris: 0, stage: 0 };
  for (const r of recs) c[r.kind]++;
  return c;
}

/** Where the points of a pass are drawn `dtSec` later: the shader's own glide
 *  (SatLayer), so a tap is matched with what is on the screen and not with where
 *  it was up to two seconds ago. A copy; the pass itself is not touched. */
export function glidePositions(buf: Float32Array, dtSec: number): Float32Array {
  const out = buf.slice();
  if (!(dtSec > 0)) return out;
  for (let b = 0; b + SAT_STRIDE <= out.length; b += SAT_STRIDE) {
    const x = out[b] + out[b + 4] * dtSec;
    out[b] = x - Math.floor(x);
    out[b + 1] = Math.min(1, Math.max(0, out[b + 1] + out[b + 5] * dtSec));
    out[b + 2] += out[b + 6] * dtSec;
  }
  return out;
}

/**
 * Two moving populations can be on at once, and a tap must pick the one drawn
 * nearest to it. Both pickers are asked at a growing radius; the first to answer
 * wins, and a satellite wins a tie.
 */
export function nearestPick<J, S>(
  junkAt: (px: number) => J | null,
  satAt: (px: number) => S | null,
  tolerancePx: number,
): J | null {
  if (!junkAt(tolerancePx)) return null; // the common case costs one pass
  for (let px = 3; ; px = Math.min(px + 3, tolerancePx)) {
    if (satAt(px)) return null;
    const j = junkAt(px);
    if (j || px >= tolerancePx) return j;
  }
}

/**
 * Where to turn the map so a tapped piece sits mid-screen: the ground below it,
 * at the zoom the reader has. Null leaves the view alone: when the piece flies
 * near or above the camera (it would end up behind it), or when a tilted view
 * would push it off the top.
 */
export function centreOn(
  at: { latDeg: number; lonDeg: number; altKm: number } | null, cameraAltKm: number | null, pitchDeg: number,
): [number, number] | null {
  if (!at || cameraAltKm == null || at.altKm > cameraAltKm / 2 || pitchDeg > 30) return null;
  return [at.lonDeg, at.latDeg];
}

// ── words ──────────────────────────────────────────────────────────────────

/** "1999-025AB" -> "1999-025". */
export function launchOf(intlDes: string | null): string | null {
  const m = /^(\d{4}-\d{3})/.exec(intlDes ?? '');
  return m ? m[1] : null;
}

/** Break-ups named on the card: matched on launch AND name, so a stage that
 *  merely shares the launch never gets the story. Sources: NASA Orbital Debris
 *  Quarterly News 27-1 (first five); US Space Command, August 2024, for 2024-140. */
const BREAKUPS: { launch: string; name: RegExp; text: string }[] = [
  { launch: '1999-025', name: /FENGYUN 1C/, text: 'China destroyed the Fengyun-1C weather satellite in an anti-satellite missile test in January 2007.' },
  { launch: '1982-092', name: /COSMOS 1408/, text: 'Russia destroyed the Cosmos 1408 satellite in an anti-satellite missile test in November 2021.' },
  { launch: '1993-036', name: /COSMOS 2251/, text: 'The dead satellite Cosmos 2251 and the working satellite Iridium 33 hit each other in February 2009.' },
  { launch: '1997-051', name: /IRIDIUM 33/, text: 'The working satellite Iridium 33 and the dead satellite Cosmos 2251 hit each other in February 2009.' },
  { launch: '2022-151', name: /CZ-6A/, text: 'The upper stage of a Chinese Long March 6A rocket broke up in November 2022.' },
  { launch: '2024-140', name: /CZ-6A/, text: 'The upper stage of a Chinese Long March 6A rocket broke up in August 2024, after launching 18 internet satellites.' },
];

export function breakupStory(r: Pick<JunkRecord, 'name' | 'intlDes'>): string | null {
  const launch = launchOf(r.intlDes);
  return BREAKUPS.find((b) => b.launch === launch && b.name.test(r.name ?? ''))?.text ?? null;
}

/** Pieces of the same launch in the layer, the piece itself included. */
export function sameLaunchCount(r: JunkRecord, recs: readonly JunkRecord[]): number {
  const launch = launchOf(r.intlDes);
  if (!launch) return 1;
  let n = 0;
  for (const o of recs) if (launchOf(o.intlDes) === launch) n++;
  return n;
}

export function fmtAge(ms: number): string {
  const h = Math.max(0, ms) / 3_600_000;
  if (h < 1) return 'under an hour';
  if (h < 48) return `${Math.round(h)} h`;
  return `${Math.round(h / 24)} days`;
}

export function junkStatusNote(recs: readonly JunkRecord[], shown: number, listAgeMs: number, stale: boolean): string {
  const c = countKinds(recs);
  const undrawn = recs.length - shown;
  return `${c.debris.toLocaleString('en-US')} debris, ${c.stage.toLocaleString('en-US')} dead rocket stages`
    + (undrawn > 0 ? ` · ${undrawn.toLocaleString('en-US')} not drawn (no usable orbit)` : '')
    + ` · orbits read ${fmtAge(listAgeMs)} ago`
    + (stale ? ' (CelesTrak is not answering, so this is the last good list)' : '');
}

/** SATCAT source codes behind 99% of the layer (celestrak.org/satcat/sources.php);
 *  any other code is shown as it is written. */
const OWNERS: Record<string, string> = {
  PRC: 'China', CIS: 'Russia / former USSR', US: 'United States', FR: 'France', IND: 'India', JPN: 'Japan',
  ITSO: 'Intelsat', SEAL: 'Sea Launch', ESA: 'European Space Agency', CHBZ: 'China / Brazil',
};

export interface JunkCard {
  kind: 'space_junk';
  title: string;
  subtitle: string;
  body: string;
  stats: { label: string; value: string }[];
  facts: { label: string; value: string }[];
  sourceTag: string;
  links: { label: string; href: string }[];
}

/**
 * The details card. `altKm` is the height at the tap (null = no position now).
 * `sc` is the SATCAT row; `catalog` says why it may be missing.
 */
export function junkCard(
  r: JunkRecord,
  recs: readonly JunkRecord[],
  live: { altKm: number | null; nowMs: number },
  sc: SatcatRecord | null,
  catalog: 'loading' | 'ready' | 'error',
): JunkCard {
  const aps = apsidesKm(r.meanMotion, r.ecc);
  const alt = live.altKm != null ? splitUnit(fmtKm(live.altKm)) : { num: '—', unit: null };
  const kmh = live.altKm != null ? orbitalSpeedKmh(r.meanMotion, live.altKm) : null;
  const spd = kmh != null ? splitUnit(fmtKmh(kmh)) : { num: '—', unit: null };
  const per = periodMinutes(r.meanMotion);
  const launch = launchOf(r.intlDes);
  const siblings = sameLaunchCount(r, recs);
  const ageDays = epochAgeDays(r.epoch, live.nowMs);
  const fact = (label: string, value: string | null) => (value ? { label, value } : null);

  return {
    kind: 'space_junk',
    title: r.name ?? `Object ${r.noradId}`,
    subtitle: `${r.kind === 'stage' ? 'Dead rocket stage' : 'Debris'}${launch ? ` · launched ${launch.slice(0, 4)}` : ''}`,
    stats: [
      { label: `Alt${alt.unit ? ` ${alt.unit}` : ''}`, value: alt.num },
      { label: `Spd${spd.unit ? ` ${spd.unit}` : ''}`, value: spd.num },
      { label: 'Incl', value: r.inclination != null ? `${r.inclination.toFixed(1)}°` : '—' },
      { label: 'Per min', value: per != null ? per.toFixed(1) : '—' },
    ],
    facts: [
      fact('Highest', aps ? fmtKm(aps.apogeeKm) : null),
      fact('Lowest', aps ? fmtKm(aps.perigeeKm) : null),
      fact('Launch date', sc?.launchDate ?? null),
      fact('Owner', sc?.owner ? OWNERS[sc.owner] ?? sc.owner : null),
      fact('Radar size', sc?.rcsMeters2 != null ? fmtSquareMeters(sc.rcsMeters2) : null),
      fact('Orbit age', ageDays != null ? fmtAge(ageDays * 86_400_000) : null),
      fact('Designator', r.intlDes),
      fact('Catalog no.', String(r.noradId)),
    ].filter((f): f is { label: string; value: string } => f != null),
    body: [
      r.kind === 'stage'
        ? 'A used rocket stage left in orbit. Nobody controls it.'
        : 'A tracked fragment. Nobody controls it.',
      breakupStory(r),
      siblings > 1 ? `${siblings.toLocaleString('en-US')} tracked pieces of junk from this launch are on the map.` : null,
      live.altKm == null ? 'No position right now: its last public orbit can no longer be worked out.' : null,
      r.kind === 'debris' ? 'The marker is a symbol. The real shape of this piece is not published.' : null,
      sc?.rcsMeters2 != null
        ? 'Radar size is how large it looks to radar, not its measured size.'
        : catalog === 'loading' ? 'Launch date, owner and radar size are loading.'
          : catalog === 'error' ? 'Launch date, owner and radar size could not be loaded.' : null,
      'The line is its real path for one full orbit. The position is worked out from its last measured orbit and drifts as that orbit ages.',
    ].filter(Boolean).join('\n'),
    sourceTag: 'SGP4',
    links: [{
      label: 'CelesTrak catalog entry',
      href: `https://celestrak.org/satcat/table-satcat.php?NORAD_CAT_ID=${r.noradId}`,
    }],
  };
}
