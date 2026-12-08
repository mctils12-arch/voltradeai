// The tile path rule, and the scan that keeps every archive URL on it.
// Run: npx tsx --test client/src/lib/tilePath.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { BUCKET_ONLY_TILES, isBucketTile, tilePath } from "./tilePath";

const here = dirname(fileURLToPath(import.meta.url));
const SRC = join(here, "..");
const PUBLIC_TILES = join(here, "..", "..", "public", "tiles");

test("power-grid archives and the place names come from the bucket proxy; the rest from the repo's /tiles/", () => {
  assert.equal(tilePath("power_us.pmtiles"), "/tiles-r2/power_us.pmtiles");
  assert.equal(tilePath("power_as_cn.pmtiles"), "/tiles-r2/power_as_cn.pmtiles");
  // the three that were missed for four months (2026-07-31 to 2026-12-08)
  for (const f of ["power_hifld.pmtiles", "power_hifld_sub.pmtiles", "power_hifld_plants.pmtiles"]) {
    assert.equal(tilePath(f), `/tiles-r2/${f}`);
    assert.equal(isBucketTile(f), true);
  }
  // 2026-12-08: the place names followed (61 MB out of the repo; the bucket held the same bytes)
  assert.equal(tilePath("places.pmtiles"), "/tiles-r2/places.pmtiles");
  assert.equal(isBucketTile("places.pmtiles"), true);
  assert.equal(tilePath("pipelines.pmtiles"), "/tiles/pipelines.pmtiles");
  assert.equal(tilePath("pipelines.meta.json"), "/tiles/pipelines.meta.json");
  assert.equal(isBucketTile("pipelines.pmtiles"), false);
});

test("an archive served from the bucket is not also kept in the repo, and every name the bucket rule covers is one the proxy passes", () => {
  // two copies drift: the page would read one while a rebuild replaced the other
  for (const f of BUCKET_ONLY_TILES) {
    assert.ok(!existsSync(join(PUBLIC_TILES, f)), `${f} is served from the bucket but still committed under client/public/tiles`);
    assert.match(f, /^[a-z0-9_]+\.pmtiles$/, "the /tiles-r2/ proxy passes only this alphabet");
  }
  for (const f of readdirSync(PUBLIC_TILES)) assert.ok(!f.startsWith("power"), `${f}: power-grid archives are not committed`);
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
