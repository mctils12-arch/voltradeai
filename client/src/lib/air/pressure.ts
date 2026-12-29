// WHERE A PLANE REALLY IS WHEN THE AIR PRESSURE IS HIGH OR LOW (2026-12-28). A plane sends its height as if the pressure
// at the sea were 1013.25 hPa everywhere. Low down that is wrong by 27 ft for each hPa: in New York on the day this was
// found (995.7 hPa) every plane on final was drawn 490 ft too high and fell onto the runway when it touched down, and in
// Chicago (1023.8) every one slid along the ground for the last mile, 290 ft too low. Pilots set the airport's own pressure
// for this. We hold it for every reporting airport already (server/airportWx.ts), so the height is set right the same way.
//
// Above FL180 everyone flies by the standard pressure: there the height stays as sent, and it fades from one to the other.

/** heights up to here are set right in full; from HEIGHT_AS_SENT_M up they stay as sent, m */
export const HEIGHT_SET_RIGHT_M = 3000;
export const HEIGHT_AS_SENT_M = 5486; // 18,000 ft
const REACH_KM = 300;
/** the weight of the standard pressure, next to none: far from every airport the lift fades to 0 */
const ALONE = 1e-7;
const KM = 111.2, BIN = 3; // degrees; a bin is wider than REACH_KM up to about 25 degrees of latitude, wider reads past that

/** What to add to a height sent, for a pressure at the sea of `hPa`. */
export const liftForPressure = (hPa: number): number => 44330.77 * (Math.pow(hPa / 1013.25, 0.190263) - 1);

export class PressureField {
  private bins = new Map<number, number[]>(); // lat, lon, lift, lat, lon, lift …
  readonly count: number;
  /** `s`: lat x 100, lon x 100, hPa x 10, for each airport */
  constructor(s: readonly number[]) {
    let n = 0;
    for (let i = 0; i + 2 < s.length; i += 3) {
      const la = s[i] / 100, lo = s[i + 1] / 100, k = this.key(Math.floor((la + 90) / BIN), Math.floor((lo + 180) / BIN));
      let b = this.bins.get(k); if (!b) this.bins.set(k, b = []);
      b.push(la, lo, liftForPressure(s[i + 2] / 10)); n++;
    }
    this.count = n;
  }
  private key(y: number, x: number): number { const w = 360 / BIN; return y * w + (((x % w) + w) % w); }
  /** Meters to add near the ground here: the airports around, the near ones first; none within reach, 0. */
  liftAt(lon: number, lat: number): number { const r = this.around(lon, lat); return r.sum / (r.weight + ALONE); }
  /** Is there an airport's pressure to go by here? */
  knows(lon: number, lat: number): boolean { return this.around(lon, lat).weight > ALONE; }
  private around(lon: number, lat: number): { sum: number; weight: number } {
    const cos = Math.max(0.1, Math.cos((lat * Math.PI) / 180)), y0 = Math.floor((lat + 90) / BIN), x0 = Math.floor((lon + 180) / BIN);
    const wide = Math.min(20, Math.ceil(REACH_KM / (BIN * KM * cos)));
    let sum = 0, weight = 0;
    for (let y = y0 - 1; y <= y0 + 1; y++) for (let x = x0 - wide; x <= x0 + wide; x++) {
      const b = this.bins.get(this.key(y, x));
      if (b) for (let i = 0; i < b.length; i += 3) {
        const dy = (b[i] - lat) * KM; let dl = b[i + 1] - lon; if (dl > 180) dl -= 360; else if (dl < -180) dl += 360;
        const dx = dl * KM * cos, d2 = dx * dx + dy * dy;
        if (d2 >= REACH_KM * REACH_KM) continue;
        const near = 1 - Math.sqrt(d2) / REACH_KM, w = (near * near) / (d2 + 25);
        sum += w * b[i + 2]; weight += w;
      }
    }
    return { sum, weight };
  }
  /** A height as sent -> the height above the sea. */
  msl(altM: number, lon: number, lat: number): number {
    if (!(altM < HEIGHT_AS_SENT_M) || altM === 0) return altM; // NaN and high up as they are; 0 is how the ground is stored
    const t = Math.max(0, Math.min(1, (HEIGHT_AS_SENT_M - altM) / (HEIGHT_AS_SENT_M - HEIGHT_SET_RIGHT_M)));
    return altM + this.liftAt(lon, lat) * t * t * (3 - 2 * t);
  }
}

let field: PressureField | null = null, readAt = 0, reading = false;
export const PRESSURE_EVERY_MS = 10 * 60_000;
/** pressures read this long ago are let go: every height is as sent again */
export const PRESSURE_TOO_OLD_MS = 3 * 3600_000;
/** A height as sent -> above the sea, with the pressures at hand; as sent while there are none. */
export const mslOf = (altM: number, lon: number, lat: number): number => (field ? field.msl(altM, lon, lat) : altM);

/** What a height on the card is: above the sea, or as the plane sent it (a pressure altitude): above 18,000 ft, on a
 *  past flight, and where no airport's pressure is at hand. Either height will do: 18,000 ft is the same in both. */
export const heightLabel = (altM: number, lon: number, lat: number, past = false): "ALT MSL" | "PRESS ALT" =>
  !past && altM < HEIGHT_AS_SENT_M && !!field?.knows(lon, lat) ? "ALT MSL" : "PRESS ALT";

/** Read the pressures when they are due. True: they are new, so what stands on the map is to be placed again. */
export async function refreshPressure(f: typeof fetch = fetch, now = Date.now()): Promise<boolean> {
  if (reading || (field && now - readAt < PRESSURE_EVERY_MS)) return false;
  reading = true;
  try {
    const r = await f("/api/data/altimeter");
    const d = r.ok ? (await r.json()) as { s?: unknown } : null;
    if (!Array.isArray(d?.s) || d.s.length < 3) return dropOld(now); // the last ones stay a while; asked again at the next call
    field = new PressureField(d.s as number[]); readAt = now;
    return true;
  } catch (e) { if (dropOld(now)) return true; throw e; } finally { reading = false; }
}
function dropOld(now: number): boolean {
  if (!field || now - readAt < PRESSURE_TOO_OLD_MS) return false;
  field = null; return true;
}
/** tests only */
export const _setPressure = (s: readonly number[] | null): void => { field = s ? new PressureField(s) : null; readAt = 0; };
