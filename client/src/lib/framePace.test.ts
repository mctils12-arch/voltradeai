// How long a frame may take on the screen it is on (client/src/lib/framePace.ts). Run:
//   npx tsx --test client/src/lib/framePace.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createFramePace, installFramePace, LEAST, screenStep, shareFor, SPREAD_MS } from "./framePace";
import { installPlacementPace, installSourceUpdateBudget } from "./manyLayers";

let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
/** a screen's calls for `n` pictures; `work(i)` tells how many pictures the page misses then, null = nothing drawn */
function run(p: ReturnType<typeof createFramePace>, hz: number, n: number, at: { t: number }, miss: (i: number) => number | null = () => null) {
  for (let i = 0; i < n; i++) {
    const m = miss(i);
    if (m !== null) p.drew(5, 1, true);
    at.t += (1000 / hz) * (1 + (m ?? 0)) + (rnd() - 0.5) * 0.4;
    p.refresh(at.t);
  }
}
const near = (ms: number, hz: number) => assert.ok(Math.abs(ms - 1000 / hz) < 0.05, `${ms} is not ${hz} a second`);

test("the screen's own rate is found, on every kind of screen, within a second of rest", () => {
  for (const hz of [50, 60, 75, 90, 120, 144, 165, 240]) {
    const p = createFramePace(), at = { t: 1000 };
    near(p.screenMs(), 60);
    run(p, hz, hz, at);
    near(p.screenMs(), hz);
  }
});

test("a page that misses pictures is not taken for a slow screen", () => {
  const p = createFramePace(), at = { t: 0 };
  run(p, 60, 60, at);
  run(p, 60, 600, at, () => 1); // the map draws, every frame takes two pictures
  near(p.screenMs(), 60);
  run(p, 60, 300, at, (i) => (i % 10 ? 2 : 0));
  near(p.screenMs(), 60);
});

test("the window moves to a faster monitor and back, map moving or not", () => {
  const p = createFramePace(), at = { t: 0 };
  run(p, 60, 60, at);
  run(p, 144, 30, at, () => 0); // moving, and fast enough to show it
  near(p.screenMs(), 144);
  run(p, 60, 45, at); // back: seen at rest
  near(p.screenMs(), 60);
  run(p, 60, 1, { t: at.t + 5000 }); // a tab in the background, then one call
  near(p.screenMs(), 60);
});

test("only rates that screens have are believed", () => {
  near(screenStep(16.9)!, 60);
  near(screenStep(6.8)!, 144);
  assert.equal(screenStep(27), null);
});

test("the spread work gets what the frame has left, never under a third, never more than all of it", () => {
  assert.equal(shareFor(3, 1000 / 60), 1);
  assert.equal(shareFor(8.1, 1000 / 60), 1);
  const s = shareFor(11.5, 1000 / 60); // the owner's PC with every layer on
  assert.ok(s > 0.4 && s < 0.5, `${s}`);
  assert.ok(11.5 + s * SPREAD_MS < 1000 / 60, "and the frame then makes the picture");
  assert.ok(shareFor(13.5, 1000 / 60) < 0.4);
  assert.ok(shareFor(11.5, 1000 / 144) < 0.4, "a screen this page can't keep up with: as many pictures as it can");
  assert.equal(shareFor(5, 1000 / 144), LEAST);
  assert.equal(shareFor(40, 1000 / 60), 1, "a slow PC: all of it is a small part of the frame");
  assert.equal(shareFor(200, 1000 / 60), 1);
  for (let r = 0; r < 60; r += 0.1) for (const hz of [60, 120, 144]) { const x = shareFor(r, 1000 / hz); assert.ok(x >= LEAST - 1e-9 && x <= 1, `${r} ${hz} ${x}`); }
});

test("while the map moves the share follows the other work; one long frame does not swing it; at rest all of it", () => {
  const p = createFramePace();
  for (let i = 0; i < 40; i++) p.drew(17, 5.5, true);
  assert.ok(p.share() < 0.5, `${p.share()}`);
  assert.ok(Math.abs(p.allow(2) - 2 * p.share()) < 1e-9);
  p.drew(400, 2, true);
  for (let i = 0; i < 3; i++) p.drew(17, 5.5, true);
  assert.ok(p.share() < 0.6 && p.share() >= LEAST);
  p.drew(6, 1, false);
  assert.equal(p.share(), 1);
  for (let i = 0; i < 40; i++) p.drew(9, 3, true);
  assert.equal(p.share(), 1, "a map with few layers is left as it was");
});

test("a frame of the map is timed, with what the spread pieces took of it, and moving is told from the camera", () => {
  let clock = 0, spread = 0; const heard: unknown[] = [];
  const m = { transform: { center: { lng: 1, lat: 2 }, zoom: 3 }, _render(n: number) { clock += n; spread += 2; return n; } };
  const own = m._render, undo = installFramePace(m, () => { const s = spread; spread = 0; return s; }, { ...createFramePace(), drew: (...a) => { heard.push(a); } }, () => clock);
  spread = 99; // left over from before
  assert.equal(m._render(10), 10);
  m._render(11);
  m.transform = { ...m.transform, zoom: 3.1 };
  m._render(12);
  assert.deepEqual(heard, [[10, 2, true], [11, 2, false], [12, 2, true]]);
  undo();
  assert.equal(m._render, own);
  installFramePace(null, () => 0)();
});

/** MapLibre's way of pausing (style/pauseable_placement.ts), with parts that take 0.25 ms */
function round(clock: { t: number }, tiles: number, parts: number) {
  class LayerPlacement { tile = 0; part = 0; continuePlacement(_t: unknown, _p: unknown, _b: unknown, _l: unknown, pause: () => boolean) {
    while (this.tile < tiles) { clock.t += 0.25; this.tile++; if (pause()) return true; }
    while (this.part < parts) { clock.t += 0.25; this.part++; if (pause()) return true; }
    return false;
  } }
  class Pauseable { left = 6; _done = false; _forceFullPlacement = false; _inProgressLayer?: LayerPlacement;
    isDone() { return this._done; }
    continuePlacement() { const t0 = clock.t, pause = () => (this._forceFullPlacement ? false : clock.t - t0 > 2);
      while (this.left > 0) { this._inProgressLayer ||= new LayerPlacement(); if (this._inProgressLayer.continuePlacement(0, 0, 0, 0, pause)) return; delete this._inProgressLayer; this.left--; }
      this._done = true; } }
  const style = { pauseablePlacement: new Pauseable(), _updatePlacement(_t: unknown) { const p = this.pauseablePlacement; if (!p.isDone()) p.continuePlacement(); return !p.isDone(); } };
  return { style, own: LayerPlacement.prototype.continuePlacement, layerClass: LayerPlacement.prototype, again: () => { style.pauseablePlacement = new Pauseable(); } };
}

test("placement stops when its part of a moving frame is used up, goes on where it stopped, and hurries at rest", () => {
  const clock = { t: 0 }, r = round(clock, 4, 20), cam = { center: { lng: 0, lat: 0 }, zoom: 4 };
  let allow = 2; const spent: number[] = [];
  const undo = installPlacementPace({ style: r.style }, () => clock.t, { movingMs: () => allow, spent: (ms) => { spent.push(ms); } });
  const frame = (move: boolean) => { if (move) cam.zoom += 0.01; const t = clock.t, more = r.style._updatePlacement(cam); clock.t += 10; return { more, took: clock.t - 10 - t }; };
  const all = (move: boolean) => { let work = 0, frames = 0, longest = 0, f; do { f = frame(move); work += f.took; frames++; longest = Math.max(longest, f.took); } while (f.more); return { work, frames, longest }; };
  const full = all(true);
  r.again(); allow = 2 / 3;
  const less = all(true);
  assert.equal(less.work, full.work, "every part of every layer is placed, none twice");
  assert.ok(less.longest <= 1, `${less.longest} ms in a frame`);
  assert.ok(less.frames > full.frames * 2);
  assert.equal(spent.length, full.frames + less.frames);
  r.again();
  assert.ok(all(false).frames < full.frames, "at rest nothing is held back");
  r.again(); r.style.pauseablePlacement._forceFullPlacement = true;
  assert.equal(all(true).frames, 1, "a round that must be done at once is");
  undo();
  assert.equal(r.layerClass.continuePlacement, r.own);
});

test("the sources' time follows too, and what they used is told", () => {
  let clock = 0, allow = 4, spent = 0;
  const made = Array.from({ length: 40 }, (_, i) => [`s${i}`, { update() { clock += 0.5; } }] as const);
  const m = { style: { tileManagers: Object.fromEntries(made), _updateSources(_t: unknown) { /* replaced */ } }, _update() { /* asks */ }, terrain: null };
  const b = installSourceUpdateBudget(m, { budgetMs: () => allow, now: () => clock, spent: (ms) => { spent += ms; } });
  const cam = { center: { lng: 0, lat: 0 }, zoom: 4 };
  const step = () => { cam.zoom += 0.01; m._update(); const t = clock; m.style._updateSources(cam); return clock - t; };
  step(); // each source's first
  spent = 0;
  assert.equal(step(), 4);
  allow = 4 / 3;
  assert.equal(step(), 3, "six sources at least, whatever they cost");
  assert.equal(spent, 7);
  b.dispose();
});

test("wiring: one place reads the screen, the map's frame is timed, both pieces ask", () => {
  const page = readFileSync("client/src/pages/datamap.tsx", "utf8");
  assert.equal(page.match(/framePace\.refresh\(/g)?.length, 1);
  assert.match(page, /installPlacementPace\(map, undefined, \{ movingMs: \(\) => framePace\.allow\(2\), spent \}\);/);
  assert.match(page, /budgetMs: \(\) => framePace\.allow\(SOURCE_UPDATE_BUDGET_MS\), spent \}\);/);
  assert.match(page, /installFramePace\(map, \(\) => \{ const ms = spreadMs; spreadMs = 0; return ms; \}\);/);
});
