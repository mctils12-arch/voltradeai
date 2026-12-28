// sky_day_build.ts: one adsb.lol day -> one .sky file, by hand (server/skyBuild.ts does the work).
//
//   node --import tsx scripts/sky_day_build.ts 2026-12-22 out/dir
//
// Never run by the server. Streams about 3.5 GB; one worker thread per core
// (SKY_WORKERS to change it), about 1 GB of memory.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { buildDay } from "../server/skyBuild";

const [day, dir] = process.argv.slice(2);
if (!/^\d{4}-\d{2}-\d{2}$/.test(day ?? "") || !dir) { console.error("usage: sky_day_build.ts YYYY-MM-DD out/dir"); process.exit(2); }
buildDay(day, { workers: Number(process.env.SKY_WORKERS) || os.cpus().length, say: (l) => console.log(l) }).then((r) => {
  if (!r) throw new Error(`${day}: adsb.lol has not published this day`);
  fs.mkdirSync(dir, { recursive: true });
  const out = path.join(dir, `${day}.sky`), tmp = `${out}.part`, fd = fs.openSync(tmp, "w");
  for (const b of r.file) fs.writeSync(fd, b);
  fs.closeSync(fd);
  fs.renameSync(tmp, out);
  console.log(JSON.stringify(r.summary));
}).catch((e: unknown) => { console.error((e as Error).message); process.exit(1); });
