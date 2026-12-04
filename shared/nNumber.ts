// US N-NUMBER -> ICAO 24-bit ADDRESS (2026-12-04, owner: "even when I type in
// an airplane … there is no ADS-B signal … can we look if there's a flight
// plan made"). A US civil aircraft's Mode S address is a deterministic
// function of its registration: the FAA assigns 0xA00001 (N1) .. 0xADF7C7
// (N99999) in registration order. Find needs the hex to read our archive for
// a tail that is not in the live snapshot or the tracked list; this computes
// it instead of asking anyone.
//
// Order inside the block: a prefix, then its letter suffixes (A, AA..AZ, B,
// BA..; at most two letters, no I or O), then each next digit's sub-block.
// N-numbers are at most 5 characters after the N, start with 1-9, and
// letters only come at the end.

const LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"; // 24: no I, no O
const BASE = 0xa00001;
/** size of the block under a digit prefix of length 1..4 */
const BLOCK = [0, 101711, 10111, 951, 35];
/** entries a prefix of length 1..4 holds before its first digit child */
const LETTER_BLOCK = [0, 601, 601, 601, 25];

/** "N843S" / "843s" -> "N843S"; null when it is not a valid US N-number */
export function normalizeNNumber(raw: string | null | undefined): string | null {
  if (!raw) return null;
  let s = String(raw).trim().toUpperCase().replace(/[\s-]/g, "");
  if (s.startsWith("N")) s = s.slice(1);
  if (!/^[1-9][0-9]{0,4}$|^[1-9][0-9]{0,3}[A-HJ-NP-Z]$|^[1-9][0-9]{0,2}[A-HJ-NP-Z]{2}$/.test(s)) return null;
  return `N${s}`;
}

/** US N-number -> lowercase 6-char ICAO hex, or null when not a valid N-number */
export function nNumberToIcao(raw: string | null | undefined): string | null {
  const n = normalizeNNumber(raw);
  if (!n) return null;
  const s = n.slice(1);
  let out = BASE + (Number(s[0]) - 1) * BLOCK[1];
  let k = 1; // digits consumed so far
  while (k < s.length) {
    const c = s[k];
    if (c >= "0" && c <= "9") {
      out += LETTER_BLOCK[k] + Number(c) * (k < 4 ? BLOCK[k + 1] : 1);
      k++;
      continue;
    }
    // letter suffix ends the registration
    const a = LETTERS.indexOf(c);
    if (k === 4) { out += a + 1; break; }
    out += a * (LETTERS.length + 1) + 1;
    if (k + 1 < s.length) out += LETTERS.indexOf(s[k + 1]) + 1;
    break;
  }
  return out.toString(16).padStart(6, "0");
}
