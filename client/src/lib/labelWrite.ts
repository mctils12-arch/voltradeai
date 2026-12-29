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
interface Placed { length: number; bytesPerElement: number; uint8: Uint8Array }
interface Letters { opacityVertexArray: Words; layoutVertexArray: { length: number }; placedSymbolArray: Placed; hasVisibleVertices: boolean; opacityVertexBuffer?: { updateData(a: Words): void } }
interface Symbols { length: number; bytesPerElement: number; int16: Int16Array; uint16: Uint16Array; uint32: Uint32Array }
interface Bucket {
  bucketInstanceId: number; allowVerticalPlacement?: boolean; symbolInstances: Symbols; text: Letters; icon: Letters; featureSortOrder?: unknown;
  layers: { layout: { get(name: string): unknown }; _unevaluatedLayout: { hasValue(name: string): boolean } }[];
  hasTextData(): boolean; hasIconData(): boolean; hasIconCollisionBoxData(): boolean; hasTextCollisionBoxData(): boolean; sortFeatures(angle: number): void;
}
interface State { opacity: number; placed: boolean }
interface Joint { text: State; icon: State }
interface Placement {
  opacities: Record<number, Joint>; transform: { bearingInRadians: number };
  retainedQueryData: Record<number, { featureSortOrder?: unknown }>; collisionCircleArrays: Record<number, unknown>;
  updateBucketOpacities?: Write;
}
type Write = (this: Placement, bucket: Bucket, tileID: unknown, seen: Record<number, boolean>, boxes?: unknown) => void;

/** bytes of one symbol and of one placed text or icon, and where the latter says it is hidden */
const SYMBOL = 64, PLACED = 48, HIDDEN_AT = 38;

const hidden = (s: State): boolean => s.opacity === 0 && !s.placed;
/** MapLibre's packOpacity: 7 bits of opacity and one for shown or not, four times */
const pack = (s: State): number => {
  if (hidden(s)) return 0;
  if (s.opacity === 1 && s.placed) return 4294967295;
  const b = Math.floor(s.opacity * 127) * 2 + (s.placed ? 1 : 0);
  return b * 16843009;
};
const plain = (l: Letters | undefined): boolean => !!l && l.opacityVertexArray?.uint32 instanceof Uint32Array && typeof l.opacityVertexArray.resize === "function"
  && l.placedSymbolArray?.bytesPerElement === PLACED && l.placedSymbolArray.uint8 instanceof Uint8Array;

/** Replaces the method on the class of `placement`. Returns undo. */
export function installLabelWrite(placement: unknown): () => void {
  const proto = placement ? (Object.getPrototypeOf(placement) as Placement) : null, stock = proto?.updateBucketOpacities;
  if (!proto || typeof stock !== "function") return () => undefined;
  /** MapLibre's class for the state of a label with its icon, from the first one seen */
  let make: (new (prev: null, step: number, text: boolean, icon: boolean, skipFade: boolean) => Joint) | null = null;
  const write: Write = function (bucket, tileID, seen, boxes) {
    const { symbolInstances: S, text, icon } = bucket, layer = bucket.layers[0], values = layer._unevaluatedLayout;
    if (!make) for (const id in this.opacities) { make = this.opacities[id].constructor as unknown as typeof make; break; }
    if (!make || bucket.allowVerticalPlacement || bucket.hasIconCollisionBoxData() || bucket.hasTextCollisionBoxData() || S.bytesPerElement !== SYMBOL || !plain(text) || !plain(icon)
      || values.hasValue("text-variable-anchor") || values.hasValue("text-variable-anchor-offset") || bucket.bucketInstanceId in this.collisionCircleArrays) return stock.call(this, bucket, tileID, seen, boxes);
    const hasText = bucket.hasTextData(), hasIcon = bucket.hasIconData(), get = (n: string) => layer.layout.get(n);
    const tn = text.layoutVertexArray.length / 4, kn = icon.layoutVertexArray.length / 4;
    const tNew = text.opacityVertexArray.length !== tn, kNew = icon.opacityVertexArray.length !== kn;
    text.opacityVertexArray.resize(tn); icon.opacityVertexArray.resize(kn);
    const T = text.opacityVertexArray.uint32, K = icon.opacityVertexArray.uint32, TP = text.placedSymbolArray.uint8, KP = icon.placedSymbolArray.uint8;
    const { int16: I, uint16: U, uint32: L } = S, opacities = this.opacities;
    let first: Joint | null = null, t = 0, k = 0, tSent = tNew, kSent = kNew, tSeen = false, kSeen = false;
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
        for (const end = t + letters / 4; t < end; t++) if (T[t] !== v) { T[t] = v; tSent = true; }
        if (v !== 0) tSeen = true;
        for (let j = 2; j < 6; j++) if (I[at + j] >= 0) TP[I[at + j] * PLACED + HIDDEN_AT] = gone;
      }
      if (U[at + 20] > 0) {
        const v = twice ? 0 : pack(state!.icon), gone = twice || hidden(state!.icon) ? 1 : 0;
        if (I[at + 6] >= 0) {
          for (const end = k + U[at + 20] / 4; k < end; k++) if (K[k] !== v) { K[k] = v; kSent = true; }
          if (v !== 0) kSeen = true;
          KP[I[at + 6] * PLACED + HIDDEN_AT] = gone;
        }
        if (I[at + 7] >= 0) { // the one for text from top to bottom, never shown here
          for (const end = k + U[at + 21] / 4; k < end; k++) if (K[k] !== 0) { K[k] = 0; kSent = true; }
          KP[I[at + 7] * PLACED + HIDDEN_AT] = gone;
        }
      }
    }
    if (t !== tn || k !== kn) throw new Error(`labels do not add up: ${t} of ${tn}, ${k} of ${kn}`); // as MapLibre does
    if (hasText) text.hasVisibleVertices = tSeen;
    if (hasIcon) icon.hasVisibleVertices = kSeen;
    bucket.sortFeatures(-this.transform.bearingInRadians);
    const q = this.retainedQueryData[bucket.bucketInstanceId];
    if (q) q.featureSortOrder = bucket.featureSortOrder;
    if (hasText && tSent) text.opacityVertexBuffer?.updateData(text.opacityVertexArray);
    if (hasIcon && kSent) icon.opacityVertexBuffer?.updateData(icon.opacityVertexArray);
  };
  proto.updateBucketOpacities = write;
  return () => { if (proto.updateBucketOpacities === write) proto.updateBucketOpacities = stock; };
}
