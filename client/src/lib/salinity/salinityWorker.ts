// Holds the salinity field and the coastline mask off the page's thread, and answers with tiles and tapped values.
import { unpackSalinity, type SalinityField, type SalinityHeader } from "../../../../shared/salinityField.ts";
import { MASK_H, MASK_W, pointAt, salinityTile, type SalinityPoint } from "./salinity.ts";

export type SalinityAsk =
  | { id: number; type: "load"; field: string; mask: string }
  | { id: number; type: "tile"; z: number; x: number; y: number; size: number }
  | { id: number; type: "point"; lon: number; lat: number };
export type SalinityAnswer =
  | { id: number; ok: false; error: string }
  | { id: number; ok: true; header?: SalinityHeader; image?: ImageBitmap | null; point?: SalinityPoint | null };

let field: SalinityField | null = null, mask: Uint8Array | null = null;

async function readMask(url: string): Promise<Uint8Array> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`coastline HTTP ${r.status}`);
  const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const ctx = new OffscreenCanvas(MASK_W, 1).getContext("2d", { willReadFrequently: true });
  if (!ctx || bmp.width !== MASK_W || bmp.height !== MASK_H) throw new Error("coastline picture not understood");
  const out = new Uint8Array(MASK_W * MASK_H);
  for (let y = 0; y < MASK_H; y++) { // a line at a time: the whole picture at once would take 26 MB
    ctx.drawImage(bmp, 0, -y);
    const row = ctx.getImageData(0, 0, MASK_W, 1).data;
    for (let x = 0; x < MASK_W; x++) out[y * MASK_W + x] = row[x * 4];
  }
  bmp.close();
  return out;
}

async function answer(m: SalinityAsk): Promise<{ a: SalinityAnswer; t: Transferable[] }> {
  if (m.type === "load") {
    const [r, sea] = await Promise.all([fetch(m.field), mask ?? readMask(m.mask)]);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    mask = sea;
    field = unpackSalinity(await r.arrayBuffer());
    return { a: { id: m.id, ok: true, header: field.header }, t: [] };
  }
  if (!field || !mask) throw new Error("salinity not loaded");
  if (m.type === "point") return { a: { id: m.id, ok: true, point: pointAt(field, mask, m.lon, m.lat) }, t: [] };
  const px = salinityTile(field, mask, m.z, m.x, m.y, m.size);
  const image = await createImageBitmap(px ? new ImageData(px, m.size, m.size) : new ImageData(1, 1));
  return { a: { id: m.id, ok: true, image }, t: [image] };
}

interface Scope { onmessage: ((e: MessageEvent<SalinityAsk>) => void) | null; postMessage(m: SalinityAnswer, t: Transferable[]): void }
const scope = globalThis as unknown as Scope;
scope.onmessage = (e) => {
  answer(e.data).then(({ a, t }) => scope.postMessage(a, t), (err) => scope.postMessage({ id: e.data.id, ok: false, error: err instanceof Error ? err.message : String(err) }, []));
};
