import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { gunzip, type MeshTile } from "./meshTile.ts";
import { buildAnyMesh } from "./solidTile.ts";
import { TileHelper } from "./tileHelper.ts";
import { buffersOf, doTile, type TileAsk, type TileSaid } from "./tileWorker.ts";

const dir = new URL("../../../public/city3d/", import.meta.url), { tiles } = JSON.parse(readFileSync(new URL("index.json", dir), "utf8")) as { tiles: Record<string, { b?: [string]; t?: [string] }> };
const bytes = (f: string): ArrayBuffer => { const b = readFileSync(new URL(f, dir)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length) as ArrayBuffer; };
const some = Object.values(tiles).find((t) => t.b && t.t)!, walls = () => ({ walls: bytes(some.b![0]), city: "" as const });

/** a helper as the browser runs one: what goes in and out is copied, and what is handed over is gone on the other side */
class Fake { onmessage: ((e: { data: TileSaid }) => void) | null = null; onerror: (() => void) | null = null; dead = false; got = 0;
  constructor(private readonly how: "works" | "breaks" | "waits" = "works") {}
  postMessage(m: TileAsk): void { this.got++; const { id, job } = structuredClone(m); if (this.how === "breaks") { queueMicrotask(() => this.onerror?.()); return; } if (this.how === "waits") return;
    void doTile(job).then((done) => ({ id, done }), (e: Error) => ({ id, error: e.message })).then((r) => { const give = "done" in r ? buffersOf(r.done) : []; const data = structuredClone(r, { transfer: give }); if (!this.dead) this.onmessage?.({ data }); }); }
  terminate(): void { this.dead = true; } }
const helper = (n: number, how?: "works" | "breaks" | "waits") => { const all: Fake[] = []; return { all, h: new TileHelper(n, () => { const f = new Fake(how); all.push(f); return f as unknown as Worker; }) }; };

test("a tile built by a helper is the tile the page would build, number for number", async () => {
  const { h, all } = helper(2), want = buildAnyMesh(await gunzip(bytes(some.b![0]))), got = (await h.build(walls())) as MeshTile;
  assert.equal(all.length, 1); assert.deepEqual(Object.keys(got).sort(), Object.keys(want).sort());
  for (const [k, v] of Object.entries(want)) { const g = (got as unknown as Record<string, unknown>)[k]; assert.deepEqual(g, v, k); }
  const t = (await h.build({ trees: bytes(some.t![0]), exag: 1.3 })) as { spz: Uint8Array; unitsPerM: number };
  assert.ok(t.spz.length > 100 && t.spz[0] === 0x1f && t.spz[1] === 0x8b && t.unitsPerM > 0, "trees come back packed");
});

test("two helpers share the work, and the second is started only when the first is busy", async () => {
  const { h, all } = helper(2); await h.build(walls()); assert.equal(all.length, 1);
  await Promise.all([1, 2, 3, 4].map(() => h.build(walls()))); assert.equal(all.length, 2); assert.ok(all.every((f) => f.got >= 2));
});

test("where helpers cannot start or break, the page builds the tile itself", async () => {
  const none = new TileHelper(2, () => { throw new Error("blocked"); }); assert.ok(((await none.build(walls())) as MeshTile).parts > 0);
  const { h, all } = helper(1, "breaks"); assert.ok(((await h.build(walls())) as MeshTile).parts > 0); assert.ok(all[0].dead);
  assert.ok(((await h.build(walls())) as MeshTile).parts > 0); assert.equal(all.length, 1, "and it does not try again");
});

test("a broken tile is an error, not a reason to build it twice; and hiding the city stops everything", async () => {
  const { h } = helper(1); await assert.rejects(h.build({ walls: new ArrayBuffer(8), city: "" }));
  const w = helper(1, "waits"), p = w.h.build(walls()); w.h.dispose(); await assert.rejects(p, /no longer needed/); assert.ok(w.all[0].dead);
});

test("the map page takes no renderer along with the tile builder", () => {
  const src = (f: string) => readFileSync(new URL(f, import.meta.url), "utf8");
  for (const f of ["meshTile.ts", "solidTile.ts", "treeTile.ts", "kits.ts", "plan.ts", "tileWorker.ts", "tileHelper.ts"]) assert.doesNotMatch(src(f), /^import (?!type)[^\n]*from "(three|\.\/photo\.ts|\.\/cityRender\.ts)"/m, f);
  assert.ok(readdirSync(new URL(".", import.meta.url)).includes("tileWorker.ts"));
});
