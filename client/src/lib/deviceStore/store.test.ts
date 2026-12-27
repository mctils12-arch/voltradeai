import { test } from "node:test";
import assert from "node:assert/strict";
import { BOX_PREFIX, DeviceStore, MAX_BUDGET, META_BOX, budgetFor } from "./store";
import { MemoryCaches } from "./memoryCaches";

const MB = 1024 * 1024;
const whole = (n: number, fill = 7) => new Response(new Uint8Array(n).fill(fill), { status: 200, headers: { "content-type": "image/png", "content-length": String(n), etag: '"e"' } });
const part = (a: number, b: number, total: number, body = b - a + 1) =>
  new Response(new Uint8Array(body).fill(a % 251), { status: 206, headers: { "content-range": `bytes ${a}-${b}/${total}`, "content-type": "application/octet-stream", etag: '"abc"' } });

test("a whole file comes back byte for byte", async () => {
  const s = new DeviceStore(new MemoryCaches(), 8 * MB);
  assert.equal(await s.get("k"), null);
  assert.equal(await s.put("k", null, whole(1000, 9)), true);
  const r = (await s.get("k"))!.res;
  assert.equal(r.status, 200);
  assert.equal(r.headers.get("content-type"), "image/png");
  assert.deepEqual(new Uint8Array(await r.arrayBuffer()), new Uint8Array(1000).fill(9));
});

test("a byte range comes back as the partial answer the map library expects", async () => {
  const s = new DeviceStore(new MemoryCaches(), 8 * MB);
  assert.equal(await s.put("k", [100, 299], part(100, 299, 5000)), true);
  const r = (await s.get("k"))!.res;
  assert.equal(r.status, 206);
  assert.equal(r.headers.get("content-range"), "bytes 100-299/5000");
  assert.equal(r.headers.get("etag"), '"abc"');
  assert.equal(r.headers.get("x-vt-content-range"), null);
  assert.equal((await r.arrayBuffer()).byteLength, 200);
});

test("the last range of a file may be shorter than asked", async () => {
  const s = new DeviceStore(new MemoryCaches(), 8 * MB);
  assert.equal(await s.put("k", [0, 16383], part(0, 499, 500)), true);
  assert.equal((await s.get("k"))!.res.headers.get("content-range"), "bytes 0-499/500");
});

test("never kept: failures, cut-short answers, a whole file sent for a range, a wrong range, unreadable or empty answers", async () => {
  const s = new DeviceStore(new MemoryCaches(), 8 * MB);
  assert.equal(await s.put("k", null, new Response("no", { status: 404 })), false);
  assert.equal(await s.put("k", [0, 99], whole(100)), false);
  assert.equal(await s.put("k", [0, 99], part(0, 99, 500, 60)), false);
  assert.equal(await s.put("k", [0, 99], part(100, 199, 500)), false);
  assert.equal(await s.put("k", null, new Response(new Uint8Array(50), { status: 200, headers: { "content-length": "100" } })), false);
  assert.equal(await s.put("k", null, new Response(new Uint8Array(0), { status: 200 })), false);
  const opaque = whole(10); Object.defineProperty(opaque, "type", { value: "opaque" });
  assert.equal(await s.put("k", null, opaque), false);
  assert.equal(await s.get("k"), null);
});

test("the total never passes the limit; what is still used stays, what is not goes", async () => {
  const caches = new MemoryCaches(), budget = 8 * MB, s = new DeviceStore(caches, budget);
  await s.put("home", null, whole(200_000));
  for (let i = 0; i < 200; i++) {
    const h = await s.get("home");               // looked at on every visit
    assert.ok(h, `home lost at ${i}`);
    await h.promote?.();
    await s.put(`t${i}`, null, whole(200_000));
    assert.ok(caches.bytes() <= budget + 200_000, `${caches.bytes()} at ${i}`);
    assert.ok((await caches.keys()).filter((n) => n.startsWith(BOX_PREFIX)).length <= 2);
  }
  assert.equal(await s.get("t0"), null);
  assert.ok(await s.get("t199"));
  assert.ok((await s.stats()).bytes <= budget + 200_000);
});

test("a file too large for the limit is not kept", async () => {
  const s = new DeviceStore(new MemoryCaches(), 8 * MB);
  assert.equal(await s.put("k", null, whole(3 * MB)), false);
});

test("a worker the browser stopped picks up where it was", async () => {
  const caches = new MemoryCaches(), a = new DeviceStore(caches, 8 * MB);
  for (let i = 0; i < 32; i++) await a.put(`t${i}`, null, whole(100_000));
  const b = new DeviceStore(caches, 8 * MB);
  assert.ok(await b.get("t0"));
  assert.equal((await b.stats()).bytes, 3_200_000);
});

test("clear removes only this store's boxes, and a file still arriving does not come back after it", async () => {
  const caches = new MemoryCaches(), s = new DeviceStore(caches, 8 * MB);
  await (await caches.open("someone-elses")).put("x", whole(5));
  await s.put("k", null, whole(1000));
  let release!: () => void;
  const slow = new Response(new ReadableStream({ start(c) { release = () => { c.enqueue(new Uint8Array(10)); c.close(); }; } }), { status: 200 });
  const late = s.put("late", null, slow);
  await s.clear();
  release();
  assert.equal(await late, false);
  assert.deepEqual((await caches.keys()).filter((n) => n.startsWith(BOX_PREFIX) || n === META_BOX), []);
  assert.ok((await caches.keys()).includes("someone-elses"));
  assert.equal((await s.stats()).bytes, 0);
});

test("a full device: the older box is given back and nothing throws", async () => {
  const caches = new MemoryCaches(), s = new DeviceStore(caches, 8 * MB);
  await s.put("a", null, whole(1000));
  caches.full = true;
  await assert.doesNotReject(s.put("b", null, whole(1000)));
  caches.full = false;
  assert.equal(await s.put("c", null, whole(1000)), true);
  assert.ok(await s.get("c"));
});

test("budget: a tenth of what the browser offers, within bounds; never read from the device's name", () => {
  assert.equal(budgetFor(2000 * MB), 200 * MB);
  assert.equal(budgetFor(300_000 * MB), MAX_BUDGET);
  assert.equal(budgetFor(200 * MB), 48 * MB);
  assert.ok(budgetFor(30 * MB) <= 10 * MB);
  assert.equal(budgetFor(undefined), 128 * MB);
});
