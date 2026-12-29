// cityPhotos.ts: GET /city3d-photo/:id.webp?px=3840, one of the openly licensed photos the 3D city wears on its walls
// (shared/cityPhotoSets.ts). Fetched once from Wikimedia Commons, stretched to a square the map can stack with the
// others, kept on disk and served from here ever after: a visitor never asks Commons, and Commons is asked once a photo.
import fs from "node:fs";
import path from "node:path";
import type { Request, Response } from "express";
import { CITY_PHOTO_SETS, commonsUrl, type CityPhoto } from "@shared/cityPhotoSets";
import { refreshStateDir } from "./crashSafeRefresh";
import { CC_CONTENT_NAMED } from "./tileCacheControl";

/** 3840 is as wide as Commons serves a copy; smaller ones are made from ours, so Commons is still asked once */
const SIZES = [1024, 2048, 3840] as const, FULL = 3840;
const RETRY_MS = 10 * 60_000, TIMEOUT_MS = 60_000, MAX_BYTES = 40e6;
const PHOTOS = new Map<string, CityPhoto>(CITY_PHOTO_SETS.flatMap((s) => s.photos.map((p): [string, CityPhoto] => [p.id, p])));

export function cityPhotoAsked(id: string, px: string): { photo: CityPhoto; px: number } | null {
  const photo = PHOTOS.get(id), n = Number(px || SIZES[1]);
  return photo && (SIZES as readonly number[]).includes(n) ? { photo, px: n } : null;
}

async function squareWebp(src: Buffer, px: number): Promise<Buffer> {
  const { default: sharp } = await import("sharp");
  return sharp(src, { limitInputPixels: 60e6 }).resize(px, px, { fit: "fill", kernel: "lanczos3" }).webp({ quality: 82 }).toBuffer();
}

export function cityPhotoHandler(deps: { dir?: string; fetchImpl?: typeof fetch; shrink?: typeof squareWebp; now?: () => number } = {}) {
  const dir = deps.dir ?? path.join(refreshStateDir(), "city_photos"), get = deps.fetchImpl ?? fetch, shrink = deps.shrink ?? squareWebp, now = deps.now ?? Date.now;
  const busy = new Map<string, Promise<string>>(), failed = new Map<string, number>();
  let line: Promise<unknown> = Promise.resolve();
  /** one at a time: a large photo takes a few hundred megabytes while it is being shrunk */
  const make = (p: CityPhoto, px: number, file: string): Promise<string> => {
    const keep = async (body: Buffer, to: string): Promise<void> => { const part = `${to}.${process.pid}.part`; await fs.promises.mkdir(dir, { recursive: true }); await fs.promises.writeFile(part, body); await fs.promises.rename(part, to); };
    const job = line.catch(() => undefined /* told to whoever asked for it */).then(async () => {
      const whole = path.join(dir, `${p.id}_${FULL}.webp`);
      if (fs.existsSync(whole)) { if (px !== FULL) await keep(await shrink(await fs.promises.readFile(whole), px), file); return file; }
      const r = await get(commonsUrl(p, FULL), { headers: { "User-Agent": "VolTradeAI/1.0 (https://voltradeai.com; map photo credits page)" }, signal: AbortSignal.timeout(TIMEOUT_MS) });
      if (!r.ok) throw new Error(`Commons answered ${r.status}`);
      const src = Buffer.from(await r.arrayBuffer());
      if (src.length > MAX_BYTES) throw new Error("photo too large");
      const full = await shrink(src, FULL); await keep(full, whole); if (px !== FULL) await keep(await shrink(full, px), file);
      return file;
    });
    line = job.catch(() => undefined /* the next one still gets its turn */);
    return job;
  };
  return async (req: Request, res: Response): Promise<void> => {
    const id = String(req.params.id || ""), ask = cityPhotoAsked(id, String(req.query.px || ""));
    if (!ask) { res.status(400).json({ error: "no such photo" }); return; }
    const file = path.join(dir, `${id}_${ask.px}.webp`);
    try {
      if (!fs.existsSync(file)) {
        if (now() - (failed.get(file) ?? -Infinity) < RETRY_MS) { res.setHeader("retry-after", "600"); res.status(503).end(); return; }
        let job = busy.get(file);
        if (!job) { job = make(ask.photo, ask.px, file); busy.set(file, job); void job.then(() => failed.delete(file), () => failed.set(file, now())).finally(() => busy.delete(file)); }
        await job;
      }
      const body = await fs.promises.readFile(file);
      res.setHeader("content-type", "image/webp"); res.setHeader("cache-control", CC_CONTENT_NAMED); res.end(body);
    } catch (e) {
      console.warn(`[3D city] photo ${id} did not come: ${e instanceof Error ? e.message : String(e)}`);
      if (!res.headersSent) { res.setHeader("retry-after", "600"); res.status(503).end(); }
    }
  };
}
