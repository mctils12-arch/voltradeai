// harnessFixtureClock — [REPAIR 2026-12-07] the visual harness's ages may not depend on how fast the run goes.
//
// The defect class: scripts/visual_check.mjs built fixtures that state an age ("read 4 minutes ago") while the
// harness was starting, and asserted the literal text on a page reached minutes later. Quick run: pass. Slow run,
// or a page late in the run: "5 min ago", fail. It had been patched three times by widening the expected text.
// CI does not run the harness (it needs a build and a browser), so what CI holds here is the generator:
//   1. the harness's fixture tables build with the clock SEALED (`--fixture-clock-check`, no browser), and every
//      route that states an age answers by the clock at the request;
//   2. the seal itself works, and still stands around both tables in the source;
//   3. the age words the harness expects are the client's own, formatter by formatter;
//   4. `textsOver` gives exactly the texts the elapsed time allows.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
// @ts-ignore — a plain .mjs module (the harness runs under node, not tsx)
import { sealClock, textsOver, skewClock, jobAgoWords, feedAgeWords, restrictionAgoWords, panelAgeWords, panelEndsWords } from "../../../scripts/visualFixtureClock.mjs";
import { ago } from "./jobsView";
import { feedAge } from "./swimFeeds";
import { ageLabel, endsLabel } from "./dataPanelsView";
import { agoWords } from "./air/flightRestrictions";

const here = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(here, "..", "..", "..");
const HARNESS = path.join(ROOT, "scripts", "visual_check.mjs");

test("the harness's fixture tables build with the clock sealed, and every age-stating route answers by the clock at the request", () => {
  const r = spawnSync(process.execPath, [HARNESS, "--fixture-clock-check"], { cwd: ROOT, encoding: "utf8", timeout: 120_000 });
  assert.equal(r.status, 0, `scripts/visual_check.mjs --fixture-clock-check failed:\n${r.stdout}\n${r.stderr}`);
  assert.match(r.stdout, /^fixture clock: tables built without reading the clock; \d+ pages make their fixtures when opened; \d+ age-stating routes answer by the clock at the request$/m);
});

test("RATCHET: the seal stands around both fixture tables in the harness source", () => {
  const src = fs.readFileSync(HARNESS, "utf8");
  const at = (needle: string) => { const i = src.indexOf(needle); assert.ok(i >= 0, `"${needle}" not found in scripts/visual_check.mjs: if it was renamed, update this test with it`); return i; };
  const seal = at("const unsealClock = sealClock("), pages = at("\nconst PAGES = {"), fixtures = at("\nconst FIXTURES = {"), unseal = at("\nunsealClock();");
  assert.ok(seal < pages && pages < fixtures && fixtures < unseal, "the clock must be sealed before PAGES and FIXTURES are built and unsealed only after both");
  assert.equal(src.split("unsealClock()").length - 1, 1, "the clock is unsealed in exactly one place");
});

test("sealClock: asking what time it is throws; a date made from a value still works; unsealing restores the clock", () => {
  const Real = Date;
  const unseal = sealClock("test");
  try {
    assert.throws(() => Date.now(), /the clock was read while the harness was starting/);
    assert.throws(() => new Date(), /the clock was read while the harness was starting/);
    assert.throws(() => (Date as unknown as () => string)(), /the clock was read while the harness was starting/);
    assert.equal(new Date(86_400_000).toISOString(), "1970-01-02T00:00:00.000Z");
    assert.equal(new Date("2026-12-07T00:00:00Z").getTime(), Real.UTC(2026, 11, 7));
    assert.equal(Date.parse("2026-12-07T00:00:00Z"), Real.UTC(2026, 11, 7));
    assert.ok(new Date(5) instanceof Real);
  } finally { unseal(); }
  assert.equal(Date, Real);
  assert.ok(Math.abs(Date.now() - Real.now()) < 50);
});

test("skewClock: the page's clock reads later by the given amount and still runs; dates made from a value are untouched", () => {
  const Real = Date;
  const g = globalThis as unknown as { window?: unknown };
  const hadWindow = "window" in g, prevWindow = g.window;
  g.window = globalThis;
  try {
    skewClock(150_000);
    // the real clock is read first: the other way round it may tick in between, and the page reads 1 ms short
    let real = Real.now();
    const a = Date.now() - real;
    assert.ok(a >= 150_000 && a < 150_050, `Date.now() is ${a} ms ahead (150,000)`);
    real = Real.now();
    const b = new Date().getTime() - real;
    assert.ok(b >= 150_000 && b < 150_050, `new Date() is ${b} ms ahead (150,000)`);
    assert.equal(new Date(5).getTime(), 5);
    assert.equal(new Date(2026, 0, 2).getDate(), 2);
    assert.ok(new Date() instanceof Real);
    assert.equal(typeof (Date as unknown as () => string)(), "string");
    assert.equal(Date.UTC(2026, 11, 7), Real.UTC(2026, 11, 7));
  } finally {
    globalThis.Date = Real;
    if (hadWindow) g.window = prevWindow; else delete g.window;
  }
});

test("the harness's age words are the client's own, at every age from now to four days", () => {
  const NOW = Date.parse("2026-12-07T00:40:00Z");
  // every half second for 4 minutes (the rounding to whole seconds), every 7 s to 3 hours (the minute and 90-minute
  // edges), then every 97 s to four days (the hour, 48-hour and day edges)
  const ages: number[] = [];
  for (let ms = 0; ms <= 240_000; ms += 500) ages.push(ms);
  for (let ms = 240_000; ms <= 3 * 3600_000; ms += 7_000) ages.push(ms);
  for (let ms = 3 * 3600_000; ms <= 4 * 86_400_000; ms += 97_000) ages.push(ms);
  // and each edge itself, one millisecond either side
  for (const edge of [59_500, 60_000, 89_500, 90_000, 5_370_000, 5_400_000, 89.5 * 60_000, 90 * 60_000, 47.5 * 3600_000, 48 * 3600_000]) ages.push(edge - 1, edge, edge + 1);
  for (const age of ages) {
    const iso = new Date(NOW - age).toISOString();
    assert.equal(jobAgoWords(age), ago(iso, NOW), `jobsView.ago at ${age} ms`);
    assert.equal(feedAgeWords(age), feedAge(NOW - age, NOW), `swimFeeds.feedAge at ${age} ms`);
    assert.equal(restrictionAgoWords(age), agoWords(NOW - age, NOW), `flightRestrictions.agoWords at ${age} ms`);
    assert.equal(panelAgeWords(age), ageLabel(NOW - age, NOW), `dataPanelsView.ageLabel at ${age} ms`);
    // a warning's end: the same span of time ahead of now, and behind it
    assert.equal(panelEndsWords(age), endsLabel(new Date(NOW + age).toISOString(), NOW), `dataPanelsView.endsLabel ${age} ms ahead`);
    assert.equal(panelEndsWords(-age), endsLabel(iso, NOW), `dataPanelsView.endsLabel ${age} ms behind`);
  }
});

test("textsOver: one text on a prompt read; both when the read crossed a rounding edge; nothing stepped over; nothing the elapsed time does not allow", () => {
  const MIN = 60_000;
  const read = (late: number) => `read ${restrictionAgoWords(4 * MIN + late)}`;
  // the page read its clock within 3 seconds of the fixture being served: exactly the fixture's 4 minutes
  assert.deepEqual(textsOver(0, 3_000, read), ["read 4 min ago"]);
  // 29.4 s later it is still 4 minutes; at 30 s the client's rounding says 5
  assert.deepEqual(textsOver(0, 29_400, read), ["read 4 min ago"]);
  assert.deepEqual(textsOver(0, 30_000, read), ["read 4 min ago", "read 5 min ago"]);
  // a page whose clock runs 150 s ahead (--late 150) must say the later age, and only that
  assert.deepEqual(textsOver(150_000, 152_000, read), ["read 7 min ago"]);
  assert.ok(!textsOver(150_000, 152_000, read).includes("read 4 min ago"));
  // seconds: every whole second in between is there, none skipped
  assert.deepEqual(textsOver(0, 4_200, (late) => jobAgoWords(late)), ["0 s ago", "1 s ago", "2 s ago", "3 s ago", "4 s ago"]);
  assert.deepEqual(textsOver(600, 600, (late) => jobAgoWords(late)), ["1 s ago"]);
  // several ages in one line move together: never the first age late and the second prompt
  const line = (late: number) => `poll ${jobAgoWords(4 * MIN + late)}, archived ${jobAgoWords(18 * MIN + late)}`;
  assert.deepEqual(textsOver(0, 31_000, line), ["poll 4 min ago, archived 18 min ago", "poll 5 min ago, archived 19 min ago"]);
  // a countdown runs the other way
  assert.deepEqual(textsOver(0, 31_000, (late) => panelEndsWords(95 * MIN - late)), ["ends in 1 h 35 min", "ends in 1 h 34 min"]);
});
