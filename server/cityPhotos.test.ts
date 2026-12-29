import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import type { AddressInfo } from "node:net";
import { CITY_PHOTO_SETS, commonsPage, commonsUrl } from "@shared/cityPhotoSets";
import { cityPhotoAsked, cityPhotoHandler } from "./cityPhotos";

test("every photo carries its maker, a license that allows paid use without share-alike, and a camera", () => {
  for (const s of CITY_PHOTO_SETS) {
    assert.equal(new Set(s.photos.map((p) => p.id)).size, s.photos.length); assert.ok(s.photos.length <= 8);
    for (const p of s.photos) {
      assert.ok(p.by && p.title); assert.match(p.license, /^(CC BY \d\.\d|CC0.*|Public domain)$/); assert.match(p.licenseUrl, p.license === "CC0" ? /^https:\/\/creativecommons\.org\/publicdomain\/zero\/1\.0\/$/ : /^https:\/\/creativecommons\.org\/licenses\/by\/\d\.\d\/$/);
      assert.equal(p.cam.length, 10); assert.ok(p.cam.every(Number.isFinite)); assert.match(p.file, /^[0-9a-f]\/[0-9a-f]{2}\/[^/]+\.jpg$/); assert.match(commonsPage(p), /^https:\/\/commons\.wikimedia\.org\/wiki\/File:/);
    }
    assert.ok(s.photos.every((p) => Math.hypot(p.cam[0], p.cam[1]) < 2600 && p.cam[2] > 0 && p.cam[2] < 1500), "taken near the place it shows, from the air or from the water (photo.ts then leaves out what boats and trees hide)");
    for (const g of s.gaps) for (const id of g.photos) assert.ok(s.photos.some((p) => p.id === id), id);
  }
});

test("two places never share a photo's name: the site keeps its copies by that name alone", () => {
  const ids = CITY_PHOTO_SETS.flatMap((s) => s.photos.map((p) => p.id)); assert.equal(new Set(ids).size, ids.length);
  assert.equal(new Set(CITY_PHOTO_SETS.map((s) => s.id)).size, CITY_PHOTO_SETS.length); for (const id of ids) assert.ok(cityPhotoAsked(id, "1024"), id);
});

test("a photo is asked for at a width Commons serves, or whole when it is no wider", () => {
  assert.equal(commonsUrl({ file: "a/ab/X.jpg", width: 5000 }, 3840), "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/X.jpg/3840px-X.jpg");
  assert.equal(commonsUrl({ file: "a/ab/X.jpg", width: 3840 }, 3840), "https://upload.wikimedia.org/wikipedia/commons/a/ab/X.jpg");
});

test("only the photos on the list, in the three sizes, can be asked for", () => {
  const id = CITY_PHOTO_SETS[0].photos[0].id;
  assert.equal(cityPhotoAsked(id, "")?.px, 2048); assert.equal(cityPhotoAsked(id, "1024")?.px, 1024); assert.equal(cityPhotoAsked(id, "3840")?.px, 3840);
  for (const [i, p] of [["../x", ""], [id, "4096"], [id, "1"], ["", ""], ["constructor", ""]]) assert.equal(cityPhotoAsked(i, p), null);
});

test("Commons is asked once a photo, however many visitors come; after a failure not again for ten minutes", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "cityphoto-")), [a, b] = CITY_PHOTO_SETS[0].photos; let asked = 0, ok = true, clock = 0;
  const fetchImpl = (async () => { asked++; await new Promise((r) => setTimeout(r, 20)); return new Response(ok ? "jpg" : "no", { status: ok ? 200 : 429 }); }) as unknown as typeof fetch;
  const app = express(); app.get("/p/:id.webp", cityPhotoHandler({ dir, fetchImpl, now: () => clock, shrink: async (s, px) => Buffer.from(`${s}${px}`) }));
  const srv = app.listen(0), at = `http://127.0.0.1:${(srv.address() as AddressInfo).port}/p/`;
  try {
    const all = await Promise.all([1, 2, 3].map(() => fetch(`${at}${a.id}.webp`))); assert.deepEqual(all.map((r) => r.status), [200, 200, 200]); assert.equal(asked, 1);
    assert.equal(await all[0].text(), "jpg38402048"); assert.equal(all[0].headers.get("content-type"), "image/webp"); assert.match(all[0].headers.get("cache-control")!, /immutable/); await Promise.all(all.slice(1).map((r) => r.arrayBuffer()));
    assert.equal(await (await fetch(`${at}${a.id}.webp`)).text(), "jpg38402048"); assert.equal(asked, 1);
    assert.equal(await (await fetch(`${at}${a.id}.webp?px=3840`)).text(), "jpg3840"); assert.equal(await (await fetch(`${at}${a.id}.webp?px=1024`)).text(), "jpg38401024"); assert.equal(asked, 1); // the other sizes come from our own copy
    ok = false; assert.equal((await fetch(`${at}${b.id}.webp`)).status, 503); assert.equal(asked, 2);
    ok = true; assert.equal((await fetch(`${at}${b.id}.webp`)).status, 503); assert.equal(asked, 2);
    clock = 11 * 60_000; assert.equal((await fetch(`${at}${b.id}.webp`)).status, 200); assert.equal(asked, 3);
    assert.equal((await fetch(`${at}nothing.webp`)).status, 400); assert.equal(asked, 3);
  } finally { srv.close(); fs.rmSync(dir, { recursive: true }); }
});
