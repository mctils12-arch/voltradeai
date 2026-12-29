// Satellite identity — EARTH TWIN E4-1 (research/earth_twin_program.md V1
// "IDENTITY BEFORE MODELS"): the click card says "this is a small payload /
// a rocket body / debris, owned by X, launched Y" from SATCAT metadata that
// already ships free with the catalog — no 3D models required to answer
// "what am I looking at?".
//
// Pure formatting only (testable without a DOM): the caller supplies the
// SATCAT record (or null while the catalog is still downloading) and an
// optional resolved operator from ./entityJoin. Every derived claim is
// LABELED derived; absent data reads as an honest gap, never a guess.

import type { SatcatRecord } from './tle.js';
import type { ResolvedOperator } from './entityJoin.js';
import { fmtSquareMeters } from '../units.js';

/** the catalogue's object types in plain words */
export function typeWord(t: SatcatRecord['objectType']): string {
  return t === 'PAYLOAD' ? 'satellite' : t === 'ROCKET BODY' ? 'dead rocket stage' : t === 'DEBRIS' ? 'debris' : 'unknown';
}

/**
 * Build the noradId → record index WITHOUT blocking a frame (E4-2 perf):
 * one synchronous Map() over ~63k entries costs ~34-54 ms on desktop
 * (measured) and multiples of that on mobile, so insertion runs in
 * `chunkSize` batches with a yield to the event loop between batches.
 * `defer` is injectable for hermetic tests (defaults to a macrotask).
 */
export async function buildNoradIndex(
  rows: SatcatRecord[],
  opts: { chunkSize?: number; defer?: () => Promise<void> } = {},
): Promise<Map<number, SatcatRecord>> {
  const chunkSize = Math.max(1, opts.chunkSize ?? 10_000);
  const defer = opts.defer ?? (() => new Promise<void>((r) => setTimeout(r, 0)));
  const map = new Map<number, SatcatRecord>();
  for (let i = 0; i < rows.length; i += chunkSize) {
    const end = Math.min(rows.length, i + chunkSize);
    for (let j = i; j < end; j++) map.set(rows[j].noradId, rows[j]);
    if (end < rows.length) await defer(); // yield between batches, never inside one
  }
  return map;
}

/**
 * SATCAT operational-status codes, per CelesTrak's documented legend
 * (celestrak.org/satcat/status.php). Raw code kept alongside the decode —
 * decode tables are documentation, not inference.
 */
export const OPS_STATUS_DECODE: Record<string, string> = {
  '+': 'operational',
  '-': 'not operational',
  P: 'partially operational',
  B: 'backup/standby',
  S: 'spare',
  X: 'extended mission',
  D: 'decayed',
  '?': 'unknown',
};

/**
 * Derive a constellation/operator lookup stem from a satellite name:
 * "STARLINK-3021" → "STARLINK", "IRIDIUM 167" → "IRIDIUM", "ISS (ZARYA)" →
 * "ISS". The stem is only a LOOKUP KEY for ./entityJoin's conservative
 * exact-variant resolver — an unmapped stem resolves to null (honest gap),
 * so this derivation can never manufacture an operator.
 */
export function nameStemForOperator(name: string | null | undefined): string | null {
  if (!name) return null;
  const stem = name.replace(/[-\s]+[\d(].*$/, '').trim();
  return stem.length >= 2 ? stem : null;
}

/**
 * Identity lines for the satellite click card. `sc === null` means the
 * SATCAT catalog is not available; `satcatState` says why, honestly.
 */
export function satelliteIdentityLines(
  sc: SatcatRecord | null,
  op: ResolvedOperator | null,
  satcatState: 'loading' | 'ready' | 'error' = 'ready',
): string[] {
  if (!sc) {
    return [
      satcatState === 'loading'
        ? 'Its type, owner and launch date are still downloading; they appear here by themselves.'
        : satcatState === 'ready'
          ? 'Not in the SATCAT catalog (a new launch, or an object it has not named yet), so its type, owner and launch date are not known here.'
          : 'Its type, owner and launch date are unavailable right now. The orbit is unaffected.',
    ];
  }
  // owner, launch date and designator are rows of their own on the card (satCard.ts)
  const lines: (string | null)[] = [
    sc.objectType
      ? `Object type: ${typeWord(sc.objectType)}` +
        (sc.objectType === 'PAYLOAD' && sc.rcsSize === 'SMALL'
          ? ', CubeSat-class size (derived from how large it looks to radar, not a catalog field)'
          : '')
      : null,
    sc.rcsMeters2 != null
      ? `Radar size: ${fmtSquareMeters(sc.rcsMeters2)}. That is how large it looks to radar, not its measured size.`
      : null,
    op
      ? `Operator: ${op.company}` +
        (op.ticker
          ? ` — ${op.ticker}${op.exchange ? ` (${op.exchange})` : ''}`
          : op.is_public
            ? ''
            : ' — no public equity') +
        ` · matched on "${op.matched_on}" (curated map, as of ${op.asof})`
      : null,
    sc.opStatus
      ? `Status: ${OPS_STATUS_DECODE[sc.opStatus] ?? `code ${sc.opStatus}, which the catalog does not explain`}`
      : null,
  ];
  return lines.filter((l): l is string => l != null);
}
