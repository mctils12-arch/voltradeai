// The tile path rule, and the scan that keeps every archive URL on it.
// Run: npx tsx --test client/src/lib/tilePath.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { isBucketTile, tilePath } from "./tilePath";

const here = dirname(fileURLToPath(import.meta.url));
const SRC = join(here, "..");
const PUBLIC_TILES = join(here, "..", "..", "public", "tiles");

test("power-grid archives come from the bucket proxy; everything else from the repo's /tiles/", () => {
  assert.equal(tilePath("power_us.pmtiles"), "/tiles-r2/power_us.pmtiles");
  assert.equal(tilePath("power_as_cn.pmtiles"), "/tiles-r2/power_as_cn.pmtiles");
  // the three that were missed for four months (2026-07-31 to 2026-12-08)
  for (const f of ["power_hifld.pmtiles", "power_hifld_sub.pmtiles", "power_hifld_plants.pmtiles"]) {
    assert.equal(tilePath(f), `/tiles-r2/${f}`);
    assert.equal(isBucketTile(f), true);
  }
  assert.equal(tilePath("places.pmtiles"), "/tiles/places.pmtiles");
  assert.equal(tilePath("pipelines.pmtiles"), "/tiles/pipelines.pmtiles");
  assert.equal(tilePath("pipelines.meta.json"), "/tiles/pipelines.meta.json");
  assert.equal(isBucketTile("places.pmtiles"), false);
});

/** every non-test source file under client/src */
function sources(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) sources(p, out);
    else if (/\.(ts|tsx)$/.test(name) && !/\.test\.tsx?$/.test(name)) out.push(p);
  }
  return out;
}

test("no source names a tile archive by a literal /tiles/ path that the repo does not hold", () => {
  // 2026-12-08: `/tiles/power_hifld.pmtiles` was not in the repo; the app server answered the range
  // read with index.html and the layer drew nothing. A literal path is allowed only when the file is
  // really in client/public/tiles, and never for a power-grid archive (those are in the bucket).
  const bad: string[] = [];
  for (const file of sources(SRC)) {
    const text = readFileSync(file, "utf8");
    for (const m of text.matchAll(/["'`/]tiles\/([A-Za-z0-9_.-]+\.(?:pmtiles|json))/g)) {
      const name = m[1];
      const where = `${relative(SRC, file)}: /tiles/${name}`;
      if (name.startsWith("power")) bad.push(`${where} (a power-grid archive is in the bucket: use tilePath)`);
      else if (!existsSync(join(PUBLIC_TILES, name))) bad.push(`${where} (not in client/public/tiles)`);
    }
  }
  assert.deepEqual(bad, []);
});

test("every tilePath(\"literal\") for a repo-served file names a file that is in the repo", () => {
  const missing: string[] = [];
  let calls = 0;
  for (const file of sources(SRC)) {
    const text = readFileSync(file, "utf8");
    for (const m of text.matchAll(/tilePath\(\s*"([^"]+)"\s*\)/g)) {
      calls++;
      const name = m[1];
      if (!isBucketTile(name) && !existsSync(join(PUBLIC_TILES, name))) missing.push(`${relative(SRC, file)}: ${name}`);
    }
  }
  assert.deepEqual(missing, []);
  assert.ok(calls >= 5, `the scan found only ${calls} tilePath("...") calls: it is not reading the sources`);
});

test("the map page builds no pmtiles:// URL outside tilePath (seafloor's come from its own region table)", () => {
  const text = readFileSync(join(SRC, "pages", "datamap.tsx"), "utf8");
  const urls = [...text.matchAll(/url:\s*`pmtiles:\/\/\$\{window\.location\.origin\}([^`]*)`/g)].map((m) => m[1]);
  assert.ok(urls.length >= 6, `found ${urls.length} pmtiles sources on the map page`);
  const offRule = urls.filter((u) => !/^\$\{tilePath\(/.test(u) && !/^\$\{r\.(demUrl|tidUrl)\}$/.test(u));
  assert.deepEqual(offRule, []);
});
