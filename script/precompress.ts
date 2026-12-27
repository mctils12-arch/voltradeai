// precompress.ts — compress the site's text files ONCE, at build time.
//
// The server compressed them again for every request: the 2.8 MB main script
// cost processor time and ~100 ms on each uncached visit, at a fast, weaker
// setting. A `.br` file beside each original is made here at a strong setting
// and sent as it is (server/static.ts). The original stays for browsers and
// range reads that do not take it.
import { brotliCompress, constants } from "node:zlib";
import { promisify } from "node:util";
import { readdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";

const br = promisify(brotliCompress);
export const PRECOMPRESSED = /\.(js|css|json|svg|wasm|txt)$/;
const MIN_BYTES = 2048;

async function walk(dir: string): Promise<string[]> {
  const out: string[] = [];
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const f = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...await walk(f)); else out.push(f);
  }
  return out;
}

export async function precompress(dir: string): Promise<{ files: number; from: number; to: number }> {
  const list = (await walk(dir)).filter((f) => PRECOMPRESSED.test(f) && path.basename(f) !== "sw.js");
  let files = 0, from = 0, to = 0;
  await Promise.all(list.map(async (f) => {
    const raw = await readFile(f);
    if (raw.length < MIN_BYTES) return;
    const out = await br(raw, { params: {
      [constants.BROTLI_PARAM_QUALITY]: raw.length > 4_000_000 ? 9 : 11, // the 5 MB airspace file: 0.3 s instead of 12
      [constants.BROTLI_PARAM_LGWIN]: 22,
      [constants.BROTLI_PARAM_SIZE_HINT]: raw.length,
    } });
    if (out.length > raw.length * 0.95) return;
    await writeFile(`${f}.br`, out);
    files++; from += raw.length; to += out.length;
  }));
  return { files, from, to };
}
