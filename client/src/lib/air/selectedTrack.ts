// SELECTED-PLANE CARD: whose data may it show (2026-12-08 repair).
//
// Owner report (live, N685GD): "it seemed to display an older version of the
// card when first clicked on". The recorded track the page holds belongs to
// the PREVIOUSLY selected plane until the newly clicked plane's own track read
// lands (that read can take seconds; the first read of a busy hex longer).
// The card readouts, the live tail and the follow camera read that held track
// without asking whose it was, so a new card opened on the old plane's
// numbers: its vertical rate, its last altitude and speed when the new plane
// had no live fix yet, and a tail drawn from the old plane's last fix to the
// new plane. The planned-route seam already asked (datamap getSeam); these
// helpers make every reader ask the same question.

/** A held track that says whose it is (datamap's trackSamplesRef shape). */
export interface OwnedTrack {
  id: string;
}

function hexKey(id: unknown): string {
  return String(id ?? '').trim().toLowerCase();
}

/**
 * The held track when it belongs to the selected plane `selectedId`, else
 * null. Case-insensitive (feed rows, the card and the track read do not agree
 * on case). No selection, or a track with no id, is never a match.
 */
export function ownTrack<T extends OwnedTrack>(track: T | null | undefined, selectedId: unknown): T | null {
  if (!track) return null;
  const want = hexKey(selectedId);
  if (!want) return null;
  return hexKey(track.id) === want ? track : null;
}

/**
 * A click that opens a DIFFERENT plane than the open card shows. The previous
 * plane's track, profile, marker and readouts are dropped at once so nothing
 * of it is painted under the new plane's title; a click on the plane whose
 * card is already open keeps its track (no flicker while it re-reads).
 */
export function isPlaneSwitch(openCard: { kind?: unknown; trailId?: unknown } | null | undefined, clickedId: unknown): boolean {
  const next = hexKey(clickedId);
  if (!next) return false;
  if (!openCard || openCard.kind !== 'aircraft') return false;
  const cur = hexKey(openCard.trailId);
  return cur !== '' && cur !== next;
}

/** A readout cell as datamap writes it: its HTML plus the last-written cache. */
type StatCell = { innerHTML: string; __vtHtml?: string };

/**
 * Reset the card's 2x2 readouts (ALT MSL, ALT AGL, GND SPD, VERT SPD) to "—"
 * when the card switches to another plane, so the previous plane's numbers are
 * never shown under the new title until the first tick writes this plane's.
 * The cells are written imperatively every frame (innerHTML plus a __vtHtml
 * cache), so they are reset the same way: remounting the grid with a React key
 * does NOT work here, because React's text child was replaced by innerHTML and
 * the unmount left the old grid in the page (three grids stacked in the card,
 * found by the plane-glide harness battery, 2026-12-15).
 */
export function resetFlightReadouts(grid: { querySelectorAll(sel: string): ArrayLike<StatCell> } | null | undefined): number {
  if (!grid) return 0;
  const cells = grid.querySelectorAll('[data-flight-stat]');
  let n = 0;
  for (let i = 0; i < cells.length; i++) {
    const el = cells[i];
    el.innerHTML = '\u2014';
    el.__vtHtml = '\u2014';
    n++;
  }
  return n;
}
