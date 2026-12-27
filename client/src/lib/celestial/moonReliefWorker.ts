// moonReliefWorker — fetch, decode and prepare one elevation picture of the Moon off the page's own thread (Law II.5).
// { id, url, spec } in; { id, data } with every buffer transferred, or { id, error }, out.
import { reliefFromPixels, type ReliefSpec } from "./moonRelief";

interface Req { id: number; url: string; spec: ReliefSpec }

self.onmessage = async (ev: MessageEvent<Req>) => {
  const { id, url, spec } = ev.data;
  const post = (self as unknown as Worker).postMessage.bind(self);
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const bmp = await createImageBitmap(await res.blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    if (bmp.width !== spec.w || bmp.height !== spec.h) throw new Error(`${bmp.width}x${bmp.height}, expected ${spec.w}x${spec.h}`);
    const ctx = new OffscreenCanvas(spec.w, spec.h).getContext("2d", { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | null;
    if (!ctx) throw new Error("no 2d context");
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    const data = reliefFromPixels(ctx.getImageData(0, 0, spec.w, spec.h).data, spec);
    post({ id, data }, [data.grid.buffer, ...data.levels.map((l) => l.d.buffer), ...(data.slope ? [data.slope.buffer] : [])]);
  } catch (e) {
    post({ id, error: String((e as Error)?.message || e) });
  }
};
