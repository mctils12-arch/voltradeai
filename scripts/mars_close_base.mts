// mars_close_base.mts: the map as it is round each craft, for scripts/mars_close_bake.py to lay the close-ups on.
//   npx tsx scripts/mars_close_base.mts <work dir> <base url of space/mars/, a dev server's>
// Runs the page's own tile maker (marsTileWorker.ts) here, so the close-ups are matched to exactly what the page draws.
import fs from "node:fs";
import { CLOSE_PATCHES } from "../client/src/lib/celestial/marsClose.ts";

const [, , dir, base] = process.argv;
const wait = new Map<number, (d: { error?: string; data?: unknown }) => void>(), port = { postMessage: (m: { id: number }) => wait.get(m.id)?.(m) } as unknown as Worker;
(globalThis as unknown as { self: unknown }).self = port;
await import("../client/src/lib/celestial/marsTileWorker.ts");
const send = (d: unknown): void => { (port.onmessage as unknown as (e: { data: unknown }) => void)({ data: d }); };
send({ levels: `${base}levels.bin`, base, tail: "" });
let n = 0;
const ask = (kind: string, t: unknown): Promise<unknown> => new Promise((ok, no) => { const id = ++n; wait.set(id, (m) => (m.error ? no(new Error(m.error)) : ok(m.data))); send({ id, kind, t }); });
fs.mkdirSync(dir, { recursive: true });
for (const p of CLOSE_PATCHES) {
  const jobs: Promise<void>[] = [], pics: number[][] = [], h: number[][] = [];
  for (let y = ((p.y - 1) >> 1) - 1; y <= (p.y >> 1) + 1; y++) for (let x = ((p.x - 1) >> 1) - 1; x <= (p.x >> 1) + 1; x++) {
    jobs.push(ask("picture", { level: 13, x, y }).then((d) => { fs.writeFileSync(`${dir}/${p.site}_p_${x}_${y}.bin`, d as Uint8Array); pics.push([x, y]); }));
  }
  for (let y = (p.y - 1) >> 3; y <= p.y >> 3; y++) for (let x = (p.x - 1) >> 3; x <= p.x >> 3; x++) {
    jobs.push(ask("height", { level: 11, x, y }).then((d) => { fs.writeFileSync(`${dir}/${p.site}_h_${x}_${y}.bin`, Buffer.from((d as { grid: Float32Array }).grid.buffer)); h.push([x, y]); }));
  }
  await Promise.all(jobs);
  fs.writeFileSync(`${dir}/${p.site}.json`, JSON.stringify({ gx: p.x, gy: p.y, pics, h }));
  console.log(p.site, pics.length, h.length);
}
process.exit(0);
