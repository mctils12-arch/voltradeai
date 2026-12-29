import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileVersions, versioned } from "./fileVersions";

const T = { files: { "cables/a.json": "0a1b2c3d", "tiles/bad.pmtiles": "nope" }, bucket: { power_us: "11223344" } };

test("the address carries the file's version", () => {
  assert.equal(versioned("/cables/a.json", T), "/cables/a.json?v=0a1b2c3d");
  assert.equal(versioned("/tiles-r2/power_us.pmtiles", T), "/tiles-r2/power_us.pmtiles?v=11223344");
});
test("a folder shipped as one set: every file in it carries the set's version", () => {
  const S = { files: { "models/": "0a1b2c3d", "cables/a.json": "11111111" } };
  assert.equal(versioned("/models/fa7x.vtm", S), "/models/fa7x.vtm?v=0a1b2c3d");
  assert.equal(versioned("/cables/b.json", S), "/cables/b.json", "other folders still need their own line");
});
test("unknown file, bad version or no table: the plain address", () => {
  assert.equal(versioned("/cables/b.json", T), "/cables/b.json");
  assert.equal(versioned("/tiles/bad.pmtiles", T), "/tiles/bad.pmtiles");
  assert.equal(versioned("/tiles-r2/power_zz.pmtiles", T), "/tiles-r2/power_zz.pmtiles");
  assert.equal(versioned("/cables/a.json"), "/cables/a.json");
});
test("the table is read from the page; a missing or broken one is empty", () => {
  const doc = (t: string | null) => ({ getElementById: (id: string) => id === "vt-file-versions" && t !== null ? { textContent: t } : null });
  assert.deepEqual(readFileVersions(doc(JSON.stringify(T))), T);
  assert.deepEqual(readFileVersions(doc(null)), {});
  assert.deepEqual(readFileVersions(doc("{")), {});
  assert.deepEqual(readFileVersions(doc("null")), {});
});
