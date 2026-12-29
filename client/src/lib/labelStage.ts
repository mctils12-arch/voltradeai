// labelStage — the end of a round of label placement is made ready over a few frames, and shown in one.
//
// WHY (owner's PC, 2026-12-28, 43 layers). MapLibre places labels 2 ms at a time, but
// ends each round in one piece: it works out how visible every label is now, and
// writes that for every corner of every letter of every layer. 40 to 90 ms in one
// frame, two or three times a second while the map moves, in frames that should
// take 22.
//
// WHAT THIS DOES. The same work, into lists of its own, a few ms a frame, while the
// map goes on with the labels of the round before. When all of it is ready, one
// frame takes it over: the lists are copied and sent, and the round counts as ended
// from that moment.
//
// THE SAME LABELS. A label's visibility at the hand-over depends on how far its last
// fade has come by then. That moment is a guess from the rounds before (`ahead`),
// and only labels in the middle of a fade can tell: a frame early or late is a tenth
// of a fade. Whatever changed meanwhile (a new tile, a layer switched) is written
// by MapLibre's own path at the hand-over, and so are layers whose labels change
// sides or direction, a round that must be done at once, and collision drawing.
//
// It reads MapLibre internals (pauseable_placement.ts, placement.ts, style.ts),
// pinned by labelStage.test.ts, which runs both side by side; if one is missing the
// map behaves as stock.

import { fillLabels, hidden, ownLists, plainLabels, sendLabels, stateClass, type Bucket, type Joint, type MakeState, type Written } from "./labelWrite.ts";

type Restore = () => void;
const none: Restore = () => undefined;

/** A round's end takes about this many frames, and in each at least MIN_MS and at most MAX_MS. */
export const FRAMES = 4, MIN_MS = 3, MAX_MS = 10;
/** states are worked out this many at a time between two looks at the clock */
const PART = 1000;

interface Placement {
  prevPlacement?: Placement | null; transform: { zoom: number; bearingInRadians: number };
  placements: Record<number, { text: boolean; icon: boolean; skipFade?: boolean }>; opacities: Record<number, Joint>;
  variableOffsets: Record<number, unknown>; placedOrientations: Record<number, unknown>;
  retainedQueryData: Record<number, { featureSortOrder?: unknown }>; collisionCircleArrays: Record<number, unknown>;
  commitTime?: number; lastPlacementChangeTime?: number; zoomAtLastRecencyCheck?: number; prevZoomAdjustment?: number;
  symbolFadeChange(now: number): number; zoomAdjustment(zoom: number): number; updateLayerOpacities?: LayerWrite;
}
interface Tile { getBucket(layer: LayerLike): (Bucket & { layerIds: string[] }) | undefined; latestFeatureIndex?: unknown }
interface LayerLike { id: string; type: string; source?: string }
type LayerWrite = (this: Placement, layer: LayerLike, tiles: Tile[]) => void;
type Continue = (this: Round, order: string[], layers: Record<string, LayerLike>, tiles: Record<string, Tile[]>) => void;
interface Round { placement: Placement; _done?: boolean; _forceFullPlacement?: boolean; _showCollisionBoxes?: boolean; continuePlacement: Continue; commit(now: number): Placement }
interface Style { placement?: Placement; pauseablePlacement?: Round; crossTileSymbolIndex?: { addLayer?: (layer: LayerLike, ...rest: unknown[]) => boolean } }

/** one tile's lists, kept from round to round */
interface Lists { text: Uint32Array; icon: Uint32Array; textMarks: Uint8Array; iconMarks: Uint8Array }
interface Ready { bucket: Bucket; lists: Lists; written: Written }
interface Stage {
  round: Round; next: Placement; before: Placement; make: MakeState; step: number; changed: boolean;
  startedAt: number; spent: number; budget: number;
  ids: string[] | null; old: string[] | null; at: number; known: boolean; layer: number; layers: Map<string, Ready[]>;
}

/** As Placement.commit works out the states, from `from` on, PART at a time. True when all are there. */
function states(s: Stage): boolean {
  const { next, before, make } = s;
  if (!s.ids) { s.ids = Object.keys(next.placements); s.at = 0; }
  if (!s.old) {
    const end = Math.min(s.ids.length, s.at + PART);
    for (; s.at < end; s.at++) {
      const id = s.ids[s.at] as unknown as number, j = next.placements[id], was = before.opacities[id];
      next.opacities[id] = new make(was ?? null, s.step, j.text, j.icon, was ? undefined : j.skipFade);
      s.changed ||= was ? j.text !== was.text.placed || j.icon !== was.icon.placed : j.text || j.icon;
    }
    if (s.at < s.ids.length) return false;
    s.old = Object.keys(before.opacities); s.at = 0;
    return false;
  }
  // those the round no longer has, while they fade
  const end = Math.min(s.old.length, s.at + PART);
  for (; s.at < end; s.at++) {
    const id = s.old[s.at] as unknown as number;
    if (next.opacities[id]) continue;
    const was = before.opacities[id], state = new make(was, s.step, false, false);
    if (hidden(state.text) && hidden(state.icon)) continue;
    next.opacities[id] = state;
    s.changed ||= was.text.placed || was.icon.placed;
  }
  if (s.at < s.old.length) return false;
  for (const kind of ["variableOffsets", "placedOrientations"] as const) for (const id in before[kind]) {
    const state = next.opacities[id];
    if (!next[kind][id] && state && !(hidden(state.text) && hidden(state.icon))) next[kind][id] = before[kind][id];
  }
  return true;
}

const shown = (layer: LayerLike, tiles: Tile[] | undefined): Bucket[] => {
  const out: Bucket[] = [];
  for (const t of tiles ?? []) { const b = t.getBucket(layer); if (b && t.latestFeatureIndex && b.layerIds[0] === layer.id) out.push(b); }
  return out;
};

export interface LabelStage { on: boolean; undo: Restore; stats(): { ended: number; ready: number; direct: number; ahead: number } }

/** Call last of the changes to label placement, once there is one. */
export function installLabelStage(style: unknown, now: () => number = () => performance.now()): LabelStage {
  const st = style as Style | null | undefined, index = st?.crossTileSymbolIndex;
  const roundClass = st?.pauseablePlacement ? (Object.getPrototypeOf(st.pauseablePlacement) as Round) : null;
  const placeClass = st?.placement ? (Object.getPrototypeOf(st.placement) as Placement) : null;
  const go = roundClass?.continuePlacement, writeLayer = placeClass?.updateLayerOpacities, stockAdd = index?.addLayer;
  let ended = 0, ready = 0, direct = 0, ahead = 0, lastMs = 0;
  const stats = () => ({ ended, ready, direct, ahead });
  if (!st || !roundClass || !placeClass || !index || typeof go !== "function" || typeof writeLayer !== "function" || typeof stockAdd !== "function"
    || typeof placeClass.symbolFadeChange !== "function" || typeof placeClass.zoomAdjustment !== "function" || !("_done" in st.pauseablePlacement!)) return { on: false, undo: none, stats };
  let stage: Stage | null = null;
  const kept = new WeakMap<Bucket, Lists>();

  const listsOf = (b: Bucket): Lists => {
    const tn = b.text.layoutVertexArray.length / 4, kn = b.icon.layoutVertexArray.length / 4, tm = b.text.placedSymbolArray.length, km = b.icon.placedSymbolArray.length;
    let l = kept.get(b);
    if (!l || l.text.length !== tn || l.icon.length !== kn || l.textMarks.length !== tm || l.iconMarks.length !== km)
      kept.set(b, (l = { text: new Uint32Array(tn), icon: new Uint32Array(kn), textMarks: new Uint8Array(tm), iconMarks: new Uint8Array(km) }));
    return l;
  };
  const begin = (round: Round): Stage | null => {
    const next = round.placement, before = next.prevPlacement;
    if (round._forceFullPlacement || round._showCollisionBoxes || !before || before !== st.placement || before.lastPlacementChangeTime === undefined) return null;
    const make = stateClass(before.opacities);
    if (!make) return null;
    const t = now();
    return { round, next, before, make, step: before.symbolFadeChange(t + ahead), changed: false, startedAt: t, spent: 0, budget: Math.min(MAX_MS, Math.max(MIN_MS, lastMs / (FRAMES - 1))), ids: null, old: null, at: 0, known: false, layer: 0, layers: new Map() };
  };
  /** one step: a part of the states, or one layer's tiles. True when nothing is left to make ready. */
  const next = (s: Stage, order: string[], layers: Record<string, LayerLike>, tiles: Record<string, Tile[]>): boolean => {
    if (!s.known) { s.known = states(s); return false; }
    while (s.layer < order.length) {
      const layer = layers[order[s.layer++]];
      if (layer?.type !== "symbol") continue;
      const buckets = shown(layer, tiles[layer.source ?? ""]);
      if (!buckets.length || !buckets.every(plainLabels)) continue;
      const seen: Record<number, boolean> = {};
      s.layers.set(layer.id, buckets.map((bucket) => {
        const lists = listsOf(bucket);
        const written = fillLabels(bucket, s.next.opacities, s.make, seen, { to: lists.text, marks: lists.textMarks, step: 1, at: 0 }, { to: lists.icon, marks: lists.iconMarks, step: 1, at: 0 }, bucket.text.opacityVertexArray.uint32, bucket.icon.opacityVertexArray.uint32);
        return { bucket, lists, written };
      }));
      return false;
    }
    return true;
  };
  const work = (s: Stage, order: string[], layers: Record<string, LayerLike>, tiles: Record<string, Tile[]>): boolean => {
    const t0 = now();
    let done = false;
    while (!(done = next(s, order, layers, tiles)) && now() - t0 < s.budget);
    s.spent += now() - t0;
    return done;
  };

  const cont: Continue = function (order, layers, tiles) {
    if (stage?.round !== this) {
      stage = null;
      go.call(this, order, layers, tiles);
      if (!this._done) return;
      stage = begin(this);
      if (!stage) return;
    }
    const s = stage;
    this._done = work(s, order, layers, tiles);
    if (!this._done) return;
    // MapLibre asks for the end in this same frame
    this.commit = (at: number) => {
      const p = s.next;
      p.commitTime = at;
      p.zoomAtLastRecencyCheck = p.transform.zoom;
      p.prevZoomAdjustment = s.before.zoomAdjustment(p.transform.zoom);
      if (s.changed) p.lastPlacementChangeTime = at;
      else if (typeof p.lastPlacementChangeTime !== "number") p.lastPlacementChangeTime = s.before.lastPlacementChangeTime;
      lastMs = s.spent;
      ahead += (Math.min(200, at - s.startedAt) - ahead) * 0.5;
      ended++;
      return p;
    };
  };
  /** layers given new numbers whose lists are still to be written */
  const renumbered = new Set<string>();
  const write: LayerWrite = function (layer, tiles) {
    const s = stage, again = renumbered.delete(layer.id);
    if (!s || this !== s.next || st.placement !== s.next) {
      if (again) s?.layers.delete(layer.id); // what was made ready was compared with other lists
      direct++;
      return writeLayer.call(this, layer, tiles);
    }
    const mine = s.layers.get(layer.id), buckets = mine && shown(layer, tiles);
    s.layers.delete(layer.id);
    if (!mine || buckets!.length !== mine.length || buckets!.some((b, i) => b !== mine[i].bucket)) { direct++; return writeLayer.call(this, layer, tiles); }
    ready++;
    for (const { bucket, lists, written } of mine) {
      const own = ownLists(bucket);
      if (written.textChanged ||= own.textFresh) own.text.to.set(lists.text);
      if (written.iconChanged ||= own.iconFresh) own.icon.to.set(lists.icon);
      for (const [side, marks] of [[own.text, lists.textMarks], [own.icon, lists.iconMarks]] as const) for (let i = 0; i < marks.length; i++) side.marks[i * side.step + side.at] = marks[i];
      sendLabels(this, bucket, written);
    }
  };
  const add = function (this: unknown, layer: LayerLike, ...rest: unknown[]): boolean {
    const changed = stockAdd.call(this as never, layer, ...rest);
    if (changed) { renumbered.add(layer.id); stage?.layers.delete(layer.id); }
    return changed;
  };
  roundClass.continuePlacement = cont;
  placeClass.updateLayerOpacities = write;
  index.addLayer = add;
  return {
    on: true, stats,
    undo: () => {
      if (roundClass.continuePlacement === cont) roundClass.continuePlacement = go;
      if (placeClass.updateLayerOpacities === write) placeClass.updateLayerOpacities = writeLayer;
      if (index.addLayer === add) index.addLayer = stockAdd;
      stage = null;
    },
  };
}
