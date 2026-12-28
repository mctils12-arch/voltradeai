// The moving Earth behind the landing page's stocks section (2026-12-28).
// Before: the section was a flat panel, and the older page's map stretched
// Antarctica into a strip along its bottom edge.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ASPECT, CITIES, LINES, SOUTH, TAIL, buildWorld, daylight, leftEdge, lineBetween, pointOn, sharpness, startShift, stepStreaks, sunOver, toWorld, unpack, worldSize, type Streak } from "./marketsEarth";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (f: string) => fs.readFileSync(path.join(here, f), "utf8");
const file = path.join(here, "../../public/landing/world.json");
const world = buildWorld(JSON.parse(fs.readFileSync(file, "utf8")));

test("the outline file is small and has no Antarctica", () => {
  assert.ok(fs.statSync(file).size < 60_000, "a phone downloads this");
  assert.ok(world.land.length > 80);
  for (const ring of world.land) assert.ok(ring.some(([, y]) => y < 1), `a shape lies wholly below ${SOUTH} degrees`);
});

test("no shape is torn across the map at the date line", () => {
  for (const s of [...world.land, ...world.borders]) for (let i = 1; i < s.length; i++) {
    assert.ok(Math.abs(s[i][0] - s[i - 1][0]) < 0.25, "a line runs right across the world");
  }
});

test("steps unpack to the points they came from", () => {
  assert.deepEqual(unpack([-1800, 780, 3600, -1350]), [[0, 0], [1, 1]]);
});

test("every line joins two known cities the short way round", () => {
  for (const [a, b] of LINES) assert.ok(CITIES[a] && CITIES[b], `${a}-${b}`);
  const pacific = lineBetween(CITIES.SFO, CITIES.TKY, 0);
  assert.ok(pacific.b[0] < 0, "San Francisco to Tokyo crosses the Pacific");
  for (const l of world.lines) {
    assert.ok(Math.abs(l.b[0] - l.a[0]) <= 0.5);
    assert.deepEqual(pointOn(l, 0), l.a);
    assert.ok(Math.abs(pointOn(l, 1)[0] - l.b[0]) < 1e-9);
  }
});

test("the lit side is where the sun is up", () => {
  const solstice = sunOver(Date.UTC(2026, 11, 21, 12, 0));
  assert.ok(Math.abs(solstice.lat + 23.4) < 0.2 && Math.abs(solstice.lon) < 1.5, JSON.stringify(solstice));
  const equinox = sunOver(Date.UTC(2026, 2, 20, 18, 0));
  assert.ok(Math.abs(equinox.lat) < 0.4 && Math.abs(equinox.lon + 90) < 3, JSON.stringify(equinox));
  const [, nyLat, nyLon] = CITIES.NYC, [, tkLat, tkLon] = CITIES.TKY;
  const noonNewYork = sunOver(Date.UTC(2026, 11, 28, 17, 0));
  assert.ok(daylight(nyLon, nyLat, noonNewYork) > 0.9);
  assert.equal(daylight(tkLon, tkLat, noonNewYork), 0);
});

test("the map always covers its box, and starts with New York and London in view", () => {
  for (const [w, h] of [[1440, 860], [2560, 700], [390, 400], [768, 480]]) {
    const { ww, wh } = worldSize(w, h);
    assert.ok(ww >= w && wh >= h - 1);
    assert.ok(Math.abs(ww / wh - ASPECT) < 0.02);
    for (const c of [CITIES.NYC, CITIES.LDN]) {
      const x = (((toWorld(c[2], c[1])[0] - startShift(w, ww, w)) % 1) + 1) % 1 * ww;
      assert.ok(x > w * (w > 900 ? 0.5 : 0.1) && x < w * 0.95, `${c[0]} at ${Math.round(x)} of ${w}`);
    }
  }
});

test("the sliding map never shows a gap, and stays within its memory limit", () => {
  for (const shift of [-3.2, -0.01, 0, 0.4, 0.999, 57.5]) {
    const left = leftEdge(shift, 1800);
    assert.ok(left <= 0 && left > -1800, `left edge ${left}`);
  }
  for (const [dpr, w, h] of [[3, 390, 400], [2, 1440, 840], [1.5, 1280, 840], [1, 2560, 900], [2, 3840, 1000]]) {
    const k = sharpness(dpr, w, h), { ww, wh } = worldSize(w, h);
    assert.ok(ww * k.map * wh * k.map * 4 < 18e6, `map ${dpr} ${w}`);
    assert.ok(k.map <= 2 && k.streaks <= 2 && k.streaks >= 1);
  }
});

test("streaks run, land and are cleared away, however long the page stays open", () => {
  let s: Streak[] = [], most = 0;
  const waits = world.lines.map(() => 0);
  for (let i = 0; i < 20_000; i++) { s = stepStreaks(s, waits, world, 16, () => 0.5); most = Math.max(most, s.length); }
  assert.ok(most > 5 && most < world.lines.length * 3, `${most} at once`);
  assert.ok(s.every((x) => x.t < 2 + TAIL));
});

test("the page loads it only when near, honors reduced motion, and says what is a picture", () => {
  const src = read("marketsEarth.ts"), landing = read("landing.tsx"), body = read("_landing_body.html.txt");
  assert.match(landing, /import\("\.\/marketsEarth"\)/);
  assert.ok(!/from "\.\/marketsEarth"/.test(landing), "it must not ship with the first screen");
  assert.match(src, /prefers-reduced-motion: reduce/);
  assert.match(src, /frameCore\(\)\.register/);
  assert.ok(!/requestAnimationFrame/.test(src), "one shared frame loop");
  assert.match(body, /only a picture, not live trades/);
  assert.match(body, /class="markets-earth" aria-hidden="true"/);
});
