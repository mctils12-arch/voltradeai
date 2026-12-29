// labelRounds — no frame places every label of the map at once.
//
// WHY (every layer on, a fast zoom out over six cities, 2026-12-29, the site's page without a screen). MapLibre works out
// which labels fit over several frames, a few ms in each. In two cases it does all of it in one frame instead, for every
// label of every layer: the longest frame of each zoom, 140 to 350 ms of its 210 to 520.
//
//  1. THE MAP TURNS FROM FLAT TO ROUND OR BACK, at zoom 10 on 3D ground and at 12 without. That is twice in a fast zoom out
//     and in. At that moment the two are the same picture, that is why the change is made there, so the labels that fitted a
//     frame ago still fit.
//  2. A LAYER IS ADDED, TAKEN OFF OR MOVED. The round under way counts layers by their place in the list, so it has to begin
//     again. It doesn't have to be done at once: MapLibre does so only for a page where the list keeps changing, which would
//     never see a round through. While layers are loading in, that is every few frames.
//
// WHAT THIS DOES. In both cases the next round goes over several frames, as while the map moves. The labels on the map stay
// as they are until it is there, and new ones fade in with it. When the list has changed for LATEST ms without a round
// getting through, one is done at once: so a page that keeps changing still gets its labels. MapLibre's way stands for the
// switch between globe and flat map by hand, where the picture does change, and for the first picture of a visit.
//
// It reads MapLibre internals (Style._updatePlacement, _layerOrderChanged, pauseablePlacement, placement, projection), pinned in labelRounds.test.ts; if one is missing the map behaves as stock. Hermetic: no maplibre, no DOM.

type Restore = () => void;
type Place = (transform: unknown, boxes: unknown, fade: unknown, across: unknown, full?: boolean) => unknown;
interface Style { _updatePlacement?: Place; _layerOrderChanged?: boolean; pauseablePlacement?: { isDone?(): boolean }; placement?: object; projection?: object }

/** so long may rounds of labels be begun again without one getting through, ms */
export const LATEST = 700;

export interface LabelRounds { undo: Restore; /** rounds that would have been one frame's work: turning flat or round, layers changed */ spread(): { turned: number; layers: number } }

export function installLabelRounds(map: unknown, now: () => number = () => performance.now()): LabelRounds {
  const st = (map as { style?: Style } | null | undefined)?.style, stock = st?._updatePlacement, count = { turned: 0, layers: 0 }, spread = () => ({ ...count });
  if (!st || typeof stock !== "function" || typeof st._layerOrderChanged !== "boolean") return { undo: () => undefined, spread };
  let shape = st.projection, shown = st.placement, since = 0; // `since`: the first round begun again after the labels now shown
  const place: Place = function (this: Style, transform, boxes, fade, across, full) {
    const same = shape === this.projection;
    shape = this.projection;
    if (!this.placement || !this.pauseablePlacement || fade === 0) return stock.call(this, transform, boxes, fade, across, full); // the first labels: at once
    if (full && same) { full = false; count.turned++; }
    if (this._layerOrderChanged && !full) {
      if (shown !== this.placement) { shown = this.placement; since = 0; }
      since ||= now();
      if (now() - since <= LATEST) {
        this._layerOrderChanged = false;
        this.pauseablePlacement = undefined; // begin again, from the list as it is now
        count.layers++;
      }
    }
    return stock.call(this, transform, boxes, fade, across, full);
  };
  st._updatePlacement = place;
  return { spread, undo: () => { if (st._updatePlacement === place) st._updatePlacement = stock; } };
}
