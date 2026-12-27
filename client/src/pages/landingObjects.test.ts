// The close-ups and the space junk section (owner-asked, 2026-12-27).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { CLOSE_UPS, SPACE_JUNK, closeUpsHtml, spaceJunkHtml, withObjects, type CloseUp, type Picture } from "./landingObjects";

const here = path.dirname(fileURLToPath(import.meta.url));
const pub = path.join(here, "../../public");
const body = fs.readFileSync(path.join(here, "_landing_body.html.txt"), "utf8");
const pic: Picture = { src: "/landing/x.webp", width: 1200, height: 750, alt: "A plane over the coast" };
const filled: CloseUp[] = CLOSE_UPS.map((o) => ({ ...o, picture: pic }));

test("one plane, one ship and one satellite, each with what it is", () => {
  assert.deepEqual(CLOSE_UPS.map((o) => o.id), ["plane", "ship", "satellite"]);
  for (const o of CLOSE_UPS) {
    assert.ok(o.title && o.line && o.then && o.model, o.id);
    assert.ok(o.facts.length >= 3, `${o.id} says too little`);
    for (const [k, v] of o.facts) assert.ok(k.trim() && v.trim() && !/unknown|n\/a|—/i.test(v), `${o.id}: ${k}`);
  }
});

test("the ship claims nothing its radio does not carry", () => {
  const ship = CLOSE_UPS.find((o) => o.id === "ship")!;
  assert.ok(!ship.facts.some(([k]) => /length|built|tonnage|owner/i.test(k)));
  assert.match(ship.model, /general/);
});

test("nothing is drawn until every picture is there: no empty frame, no half section", () => {
  assert.equal(closeUpsHtml(CLOSE_UPS.map((o) => ({ ...o, picture: null }))), "");
  assert.equal(closeUpsHtml(filled.map((o, i) => (i ? o : { ...o, picture: null }))), "");
  assert.equal(spaceJunkHtml(null), "");
});

test("with pictures, each object shows its name, every fact and a described, lazy picture", () => {
  const html = closeUpsHtml(filled);
  for (const o of filled) {
    assert.ok(html.includes(`<h3>${o.title}</h3>`));
    for (const [k, v] of o.facts) assert.ok(html.includes(`<dt>${k}</dt><dd>${v}</dd>`));
  }
  assert.equal(html.match(/<img /g)?.length, 3);
  assert.equal(html.match(/loading="lazy"/g)?.length, 3);
  assert.match(spaceJunkHtml(pic), /loading="lazy"[^>]*alt="A plane over the coast"/);
});

test("text from a record cannot become markup", () => {
  const html = closeUpsHtml(filled.map((o) => ({ ...o, title: '<img src=x onerror="1">' })));
  assert.ok(!html.includes("<img src=x"));
});

test("both slots are in the page once and are always filled in", () => {
  for (const slot of ["<!--close-ups-->", "<!--space-junk-->"]) {
    assert.equal(body.split(slot).length, 2, slot);
    assert.ok(!withObjects(body).includes(slot));
  }
});

test("a picture the page uses is a file we ship, and the page stays light on a phone", () => {
  const used = [...CLOSE_UPS.map((o) => o.picture), SPACE_JUNK.picture].filter((p): p is Picture => p !== null);
  for (const p of used) {
    const f = path.join(pub, p.src);
    assert.ok(fs.existsSync(f), `missing ${p.src}`);
    assert.ok(fs.statSync(f).size <= 180_000, `${p.src} is over 180 KB`);
    assert.ok(p.alt.length >= 20 && p.width >= 1000, p.src);
  }
  const dir = path.join(pub, "landing");
  const total = fs.readdirSync(dir).reduce((n, f) => n + fs.statSync(path.join(dir, f)).size, 0);
  assert.ok(total <= 1_100_000, `landing pictures total ${total} bytes`);
});
