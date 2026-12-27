// live_heap_names.ts — turn the positions of /api/health's live-heap rows into
// file, line and function names (server/liveHeap.ts says why they are positions).
//   npx tsx scripts/live_heap_names.ts <saved /api/health answer>
// Run it on the commit the server runs: the same source gives the same bundle.
import { readFileSync } from "node:fs";
import { SourceMap } from "node:module";
import { buildServer } from "../script/serverBundle";

const { rows, read_at, total_mb } = JSON.parse(readFileSync(process.argv[2], "utf-8")).checks.memory.detail.live_heap as { rows: { at: string; mb: number }[]; read_at: string; total_mb: number };
const out = await buildServer({ write: false, sourcemap: "external", outfile: "dist/index.cjs" });
const map = new SourceMap(JSON.parse(out.outputFiles!.find((f) => f.path.endsWith(".map"))!.text));
console.log(`live JavaScript heap by allocating code, ${total_mb} MB, read ${read_at}`);
for (const r of rows) {
  const m = /^index\.cjs:(\d+):(\d+)$/.exec(r.at);
  const e = m ? map.findEntry(Number(m[1]) - 1, Number(m[2]) - 1) as { originalSource?: string; originalLine?: number; name?: string } : null;
  console.log(`${r.mb.toFixed(1).padStart(8)} MB  ${e?.originalSource ? `${e.originalSource.replace(/^(\.\.\/)+/, "")}:${e.originalLine! + 1} ${e.name ?? ""}` : r.at}`);
}
