// labelWrite — how visible each label and icon is, written to the graphics chip in one plain pass.
//
// WHY (owner's PC, 2026-12-28, a fast zoom out with 43 layers on). After each round
// of label placement MapLibre writes the visibility of every corner of every letter
// again, for each tile where any label changed: 45 to 64 ms in one piece, in frames
// that should take 22. It makes an object per symbol and per letter group, and calls
// a function that checks the size of the list for every letter.
//
// WHAT THIS DOES. The same numbers in the same places, read and written straight in
// the lists. And a tile whose numbers come out as they were is not sent again.
// Labels that can change sides or run top to bottom, and MapLibre's own collision
// drawing, go to MapLibre.
//
// It reads MapLibre internals (array_types.g.ts, placement.ts), pinned by
// labelWrite.test.ts, which runs both side by side; if one is missing the map
// behaves as stock.

interface Words { length: number; uint32: Uint32Array; resize(n: number): void }
export interface Placed { length: number; bytesPerElement: number; uint8: Uint8Array }
export interface Letters { opacityVertexArray: Words; layoutVertexArray: { length: number }; placedSymbolArray: Placed; hasVisibleVertices: boolean; opacityVertexBuffer?: { updateData(a: Words): void } }
interface Symbols { length: number; bytesPerElement: number; int16: Int16Array; uint16: Uint16Array; uint32: Uint32Array }
export interface Bucket {
  bucketInstanceId: number; allowVerticalPlacement?: boolean; symbolInstances: Symbols; text: Letters; icon: Letters; featureSortOrder?: unknown;
  layers: { layout: { get(name: string): unknown }; _unevaluatedLayout: { hasValue(name: string): boolean } }[];
  hasTextData(): boolean; hasIconData(): boolean; hasIconCollisionBoxData(): boolean; hasTextCollisionBoxData(): boolean; sortFeatures(angle: number): void;
}
export interface State { opacity: number; placed: boolean }
export interface Joint { text: State; icon: State }
interface Placement {
  opacities: Record<number, Joint>; transform: { bearingInRadians: number };
  retainedQueryData: Record<number, { featureSortOrder?: unknown }>; collisionCircleArrays: Record<number, unknown>;
  updateBucketOpacities?: Write;
}
type Write = (this: Placement, bucket: Bucket, tileID: unknown, seen: Record<number, boolean>, boxes?: unknown) => void;

/** bytes of one symbol and of one placed text or icon, and where the latter says it is hidden */
const SYMBOL = 64, PLACED = 48, HIDDEN_AT = 38;

export const hidden = (s: State): boolean => s.opacity === 0 && !s.placed;
/** MapLibre's packOpacity: 7 bits of opacity and one for shown or not, four times */
const pack = (s: State): number => {
  if (hidden(s)) return 0;
  if (s.opacity === 1 && s.placed) return 4294967295;
  const b = Math.floor(s.opacity * 127) * 2 + (s.placed ? 1 : 0);
  return b * 16843009;
};
const plain = (l: Letters | undefined): boolean => !!l && l.opacityVertexArray?.uint32 instanceof Uint32Array && typeof l.opacityVertexArray.resize === "function"
  && l.placedSymbolArray?.bytesPerElement === PLACED && l.placedSymbolArray.uint8 instanceof Uint8Array;

/** MapLibre's class for the state of a label with its icon */
export type MakeState = new (prev: Joint | null, step: number, text: boolean, icon: boolean, skipFade?: boolean) => Joint;

/** Can this tile's labels be written here? Not where they change sides or direction, or with MapLibre's collision drawing on. */
export function plainLabels(b: Bucket): boolean {
  const values = b.layers[0]._unevaluatedLayout;
  return !b.allowVerticalPlacement && !b.hasIconCollisionBoxData() && !b.hasTextCollisionBoxData() && b.symbolInstances.bytesPerElement === SYMBOL && plain(b.text) && plain(b.icon)
    && !values.hasValue("text-variable-anchor") && !values.hasValue("text-variable-anchor-offset");
}

/** Where the numbers go: one visibility per corner group, and per placed text or icon a mark that it is hidden. */
export interface Side { to: Uint32Array; marks: Uint8Array; step: number; at: number }
export interface Written { textChanged: boolean; iconChanged: boolean; textSeen: boolean; iconSeen: boolean }
/** The bucket's own lists, sized for its letters. `fresh`: they were not, so nothing in them counts. */
export function ownLists(b: Bucket): { text: Side; icon: Side; textFresh: boolean; iconFresh: boolean } {
  const side = (l: Letters) => { const n = l.layoutVertexArray.length / 4, fresh = l.opacityVertexArray.length !== n; l.opacityVertexArray.resize(n); if (fresh) l.opacityVertexArray.uint32.fill(0); return { fresh, side: { to: l.opacityVertexArray.uint32, marks: l.placedSymbolArray.uint8, step: PLACED, at: HIDDEN_AT } }; };
  const t = side(b.text), k = side(b.icon);
  return { text: t.side, icon: k.side, textFresh: t.fresh, iconFresh: k.fresh };
}

/** Every visibility of one tile's labels, in MapLibre's order. A label's letters all have the same number, in every list here. "changed" is against `textWas` and `iconWas`, which may be the lists written to. */
export function fillLabels(bucket: Bucket, opacities: Record<number, Joint>, make: MakeState, seen: Record<number, boolean>, text: Side, icon: Side, textWas: Uint32Array, iconWas: Uint32Array): Written {
  const hasText = bucket.hasTextData(), hasIcon = bucket.hasIconData(), layer = bucket.layers[0], get = (n: string) => layer.layout.get(n);
  const tn = bucket.text.layoutVertexArray.length / 4, kn = bucket.icon.layoutVertexArray.length / 4;
  const T = text.to, K = icon.to, TP = text.marks, KP = icon.marks, tStep = text.step, tAt = text.at, kStep = icon.step, kAt = icon.at, S = bucket.symbolInstances;
  const { int16: I, uint16: U, uint32: L } = S;
  let first: Joint | null = null, t = 0, k = 0, tSent = false, kSent = false, tSeen = false, kSeen = false;
  for (let s = 0, n = S.length; s < n; s++) {
    const at = s * (SYMBOL / 2), id = L[s * (SYMBOL / 4) + 12], twice = seen[id];
    let state: Joint | undefined = opacities[id];
    if (!twice && !state) { // not placed yet: shown at once where nothing can be in its way
      if (!first) {
        const textOver = !!get("text-allow-overlap"), iconOver = !!get("icon-allow-overlap");
        first = new make(null, 0, textOver && (iconOver || !hasIcon || !!get("icon-optional")), iconOver && (textOver || !hasText || !!get("text-optional")), true);
      }
      state = opacities[id] = first;
    }
    seen[id] = true;
    const letters = U[at + 18] + U[at + 19];
    if (letters > 0) {
      const v = twice ? 0 : pack(state!.text), gone = twice || hidden(state!.text) ? 1 : 0;
      const end = t + letters / 4; // one number for all letters of a label: where the first is right, all are
      if (T[t] === v && textWas[t] === v) t = end;
      else for (; t < end; t++) { if (textWas[t] !== v) tSent = true; T[t] = v; }
      if (v !== 0) tSeen = true;
      for (let j = 2; j < 6; j++) if (I[at + j] >= 0) TP[I[at + j] * tStep + tAt] = gone;
    }
    if (U[at + 20] > 0) {
      const v = twice ? 0 : pack(state!.icon), gone = twice || hidden(state!.icon) ? 1 : 0;
      if (I[at + 6] >= 0) {
        const end = k + U[at + 20] / 4;
        if (K[k] === v && iconWas[k] === v) k = end;
        else for (; k < end; k++) { if (iconWas[k] !== v) kSent = true; K[k] = v; }
        if (v !== 0) kSeen = true;
        KP[I[at + 6] * kStep + kAt] = gone;
      }
      if (I[at + 7] >= 0) { // the one for text from top to bottom, never shown here
        for (const end = k + U[at + 21] / 4; k < end; k++) { if (iconWas[k] !== 0) kSent = true; K[k] = 0; }
        KP[I[at + 7] * kStep + kAt] = gone;
      }
    }
  }
  if (t !== tn || k !== kn) throw new Error(`labels do not add up: ${t} of ${tn}, ${k} of ${kn}`); // as MapLibre does
  return { textChanged: tSent, iconChanged: kSent, textSeen: tSeen, iconSeen: kSeen };
}

/** What MapLibre does once a tile's lists hold the new numbers; a list that came out as it was is not sent again. */
export function sendLabels(p: Pick<Placement, "transform" | "retainedQueryData">, bucket: Bucket, w: Written): void {
  const hasText = bucket.hasTextData(), hasIcon = bucket.hasIconData();
  if (hasText) bucket.text.hasVisibleVertices = w.textSeen;
  if (hasIcon) bucket.icon.hasVisibleVertices = w.iconSeen;
  bucket.sortFeatures(-p.transform.bearingInRadians);
  const q = p.retainedQueryData[bucket.bucketInstanceId];
  if (q) q.featureSortOrder = bucket.featureSortOrder;
  if (hasText && w.textChanged) bucket.text.opacityVertexBuffer?.updateData(bucket.text.opacityVertexArray);
  if (hasIcon && w.iconChanged) bucket.icon.opacityVertexBuffer?.updateData(bucket.icon.opacityVertexArray);
}

/** the class, from the first state in the list */
export function stateClass(opacities: Record<number, Joint>): MakeState | null {
  for (const id in opacities) return opacities[id].constructor as unknown as MakeState;
  return null;
}

/** Replaces the method on the class of `placement`. Returns undo. */
export function installLabelWrite(placement: unknown): () => void {
  const proto = placement ? (Object.getPrototypeOf(placement) as Placement) : null, stock = proto?.updateBucketOpacities;
  if (!proto || typeof stock !== "function") return () => undefined;
  let make: MakeState | null = null;
  const write: Write = function (bucket, tileID, seen, boxes) {
    make ??= stateClass(this.opacities);
    if (!make || !plainLabels(bucket) || bucket.bucketInstanceId in this.collisionCircleArrays) return stock.call(this, bucket, tileID, seen, boxes);
    const own = ownLists(bucket), w = fillLabels(bucket, this.opacities, make, seen, own.text, own.icon, own.text.to, own.icon.to);
    w.textChanged ||= own.textFresh; w.iconChanged ||= own.iconFresh;
    sendLabels(this, bucket, w);
  };
  proto.updateBucketOpacities = write;
  return () => { if (proto.updateBucketOpacities === write) proto.updateBucketOpacities = stock; };
}
