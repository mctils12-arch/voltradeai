// Fetches a photo, makes its smaller copies and packs them all, away from the page: the map keeps moving meanwhile.
import { copies, packBc7, packedBytes } from "./bc7.ts";

export interface PhotoAsk { id: number; url: string; px: number }
export type PhotoSaid = { id: number; packed: Uint8Array } | { id: number; error: string };

export async function packPhoto(url: string, px: number): Promise<Uint8Array> {
  const r = await fetch(url); if (!r.ok) throw new Error(`photo ${r.status}`);
  let from: CanvasImageSource & { close?: () => void } = await createImageBitmap(await r.blob()); const out = new Uint8Array(packedBytes(px)); let at = 0;
  for (const s of copies(px)) {
    const c = new OffscreenCanvas(s, s), g = c.getContext("2d", { willReadFrequently: true })!; g.imageSmoothingQuality = "high"; g.drawImage(from, 0, 0, s, s); from.close?.(); from = c;
    packBc7(g.getImageData(0, 0, s, s).data, s, s, out, at); at += s * s;
  }
  return out;
}

// inert outside a worker (tests import packPhoto)
if (typeof self !== "undefined" && typeof document === "undefined" && typeof self.postMessage === "function") {
  self.onmessage = (e: MessageEvent<PhotoAsk>) => {
    const { id, url, px } = e.data, say = (m: PhotoSaid, give: Transferable[] = []) => (self as unknown as Worker).postMessage(m, give);
    packPhoto(url, px).then((packed) => say({ id, packed }, [packed.buffer]), (err) => say({ id, error: err instanceof Error ? err.message : String(err) }));
  };
}
