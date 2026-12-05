// elevationWorker — fetch + decode one terrarium DEM tile OFF the main thread
// (A3, 2026-12-05; Law II.5: "fetch → createImageBitmap in a Worker →
// transfer"). lib/elevation.ts posts { key, url }; the answer is
// { key, size, grid } with the Int16 metre grid TRANSFERRED (no copy), or
// { key, error } — the main thread then records the tile as failed and
// keeps answering "no ground yet" for it. Never a guessed height.
import { decodeTerrariumRGBA } from "./elevationDecode";

interface Req { key: string; url: string }

self.onmessage = async (ev: MessageEvent<Req>) => {
  const { key, url } = ev.data;
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const bmp = await createImageBitmap(await r.blob());
    const size = bmp.width || 256;
    const cv = new OffscreenCanvas(size, size);
    const ctx = cv.getContext("2d", { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | null;
    if (!ctx) throw new Error("no 2d context");
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    const grid = decodeTerrariumRGBA(ctx.getImageData(0, 0, size, size).data, size);
    (self as unknown as Worker).postMessage({ key, size, grid }, [grid.buffer]);
  } catch (e) {
    (self as unknown as Worker).postMessage({ key, error: String((e as Error)?.message || e) });
  }
};
