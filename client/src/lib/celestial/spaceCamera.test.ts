// The space frame's own camera, driven like a person would: wheel, fingers, taps, flights. No graphics chip: the Moon is
// a stand-in that writes down the camera it was asked to draw with, and the clock and frames are ours.
import test from "node:test";
import { LUNAR_SITES } from "./lunarMissions.ts";
import assert from "node:assert/strict";
import { MARS_SITES } from "./marsMissions.ts";
import type { MoonView } from "./moonGlobeMath.ts";
import type { SpaceCaption, SpaceFrameHandle, SpaceFrameOptions, SpaceView } from "./spaceFrame.ts";

const G = globalThis as any;
let now = 1000;
let frames = new Map<number, (t: number) => void>();
let nextId = 1;
const kept: Record<string, unknown> = {};
const put = (k: string, v: unknown): void => { kept[k] = Object.getOwnPropertyDescriptor(G, k); Object.defineProperty(G, k, { value: v, configurable: true, writable: true }); };
const paint = (): unknown => new Proxy({} as any, {
  get: (t, k) => k in t ? t[k] : k === "measureText" ? (s: string) => ({ width: s.length * 6 })
    : k === "createImageData" ? (w: number, h: number) => ({ data: new Uint8ClampedArray(4 * w * h) })
      : /^create.*Gradient$/.test(String(k)) ? () => ({ addColorStop() { /* */ } }) : () => undefined,
  set: (t, k, v) => { t[k] = v; return true; },
});
const el = (): unknown => ({ style: {}, width: 0, height: 0, getContext: (t: string) => (t === "2d" ? paint() : null), remove() { /* */ }, addEventListener() { /* */ }, removeEventListener() { /* */ } });

test.before(() => {
  put("performance", { now: () => now });
  put("requestAnimationFrame", (f: (t: number) => void) => { frames.set(nextId, f); return nextId++; });
  put("cancelAnimationFrame", (i: number) => frames.delete(i));
  put("document", { createElement: el, hidden: false });
  put("window", G);
  put("fetch", () => new Promise(() => { /* never */ }));
  put("Image", class { addEventListener(): void { /* */ } });
});
test.after(() => { for (const [k, d] of Object.entries(kept)) if (d) Object.defineProperty(G, k, d as PropertyDescriptor); else delete G[k]; });

const W = 1440, H = 900, DEG = Math.PI / 180;
interface Rig { h: SpaceFrameHandle; run(ms: number, each?: () => void): void; wheel(dy: number, x?: number, y?: number): void; view(): MoonView; ptr(t: string, id: number, x: number, y: number, button?: number): void; twice(x: number, y: number, shift?: boolean): void; tap(x: number, y: number, type?: string): void; said: { site: string[]; body: string[]; empty: number; ground?: string; views: (SpaceView | null)[]; captions: SpaceCaption[] } }
/** the stand-in's ground height, metres, and how tall it says a lander stands, CSS px. */
<<<<<<< HEAD
const ground = { m: 0, tall: 0, warmed: "", tell: () => { /* the Moon says it has changed */ } };
async function rig(day = 0, more: Partial<SpaceFrameOptions> = {}): Promise<Rig> {
=======
const ground = { m: 0, tall: 0, tell: () => { /* the Moon says it has changed */ } };
async function rig(day = 0, more: Partial<SpaceFrameOptions> = {}, [wide, tall] = [W, H]): Promise<Rig> {
>>>>>>> origin/claude/deep-space-craft
  const { mountSpaceFrame } = await import("./spaceFrame.ts");
  frames = new Map();
  let view: MoonView | null = null;
  const on: Record<string, (e: unknown) => void> = {};
  const said: Rig["said"] = { site: [], body: [], empty: 0, views: [], captions: [] };
<<<<<<< HEAD
  const box = { clientWidth: W, clientHeight: H, firstChild: null, insertBefore() { /* */ }, style: {}, getBoundingClientRect: () => ({ left: 0, top: 0, width: W, height: H }), addEventListener: (k: string, f: (e: unknown) => void) => { on[k] = f; }, removeEventListener() { /* */ } };
  const moon = (changed: () => void) => ((ground.tell = changed), { ready: true, canvas: { width: 1, height: 1 }, heightM: () => ground.m, standing: () => ground.tall, warm: (c: { model: string }) => { ground.warmed = c.model; }, credits: () => [{ text: "Kaguya", short: "©JAXA/SELENE" }], stats: () => ({}), dispose() { /* */ }, resize() { /* */ }, render: (v: MoonView) => { view = v; return false; } });
=======
  const box = { clientWidth: wide, clientHeight: tall, firstChild: null, insertBefore() { /* */ }, style: {}, getBoundingClientRect: () => ({ left: 0, top: 0, width: wide, height: tall }), addEventListener: (k: string, f: (e: unknown) => void) => { on[k] = f; }, removeEventListener() { /* */ } };
  const moon = (changed: () => void) => ((ground.tell = changed), { ready: true, canvas: { width: 1, height: 1 }, heightM: () => ground.m, standing: () => ground.tall, credits: () => [{ text: "Kaguya", short: "©JAXA/SELENE" }], stats: () => ({}), dispose() { /* */ }, resize() { /* */ }, render: (v: MoonView) => { view = v; return false; } });
>>>>>>> origin/claude/deep-space-craft
  const h = mountSpaceFrame(box as unknown as HTMLElement, {
    timeMs: Date.UTC(2026, 11, 29, 16) + day * 86_400_000, mountMoon: moon as never, mountMars: moon as never,
    getMapSeam: () => ({ zoom: 1, minZoom: 0, centerLatDeg: 35, centerLonDeg: -80 }), applyEarthAnchor() { /* */ }, recenterMap() { /* */ }, onExitToMap() { /* */ },
    onFocusSite: (id) => { if (id) said.site.push(id); }, onFocusBody: (id) => { if (id) said.body.push(id); }, onEmptyTap: (g) => { said.empty++; said.ground = g; },
    onView: (v) => { said.views.push(v); }, onCaption: (c) => { said.captions.push(c); },
    ...more,
  });
  return {
    said, tap: (x, y, pointerType = "mouse") => { on.pointerdown({ pointerId: 9, clientX: x, clientY: y, button: 0 }); on.pointerup({ pointerId: 9 }); on.click({ clientX: x, clientY: y, pointerType, target: null, stopPropagation() { /* */ } }); },
    h, view: () => view!,
    run(ms, each) { for (let t = 0; t < ms; t += 16) { now += 16; const f = [...frames.values()]; frames.clear(); f.forEach((g) => g(now)); each?.(); } },
    wheel: (deltaY, x = wide / 2, y = tall / 2) => on.wheel({ deltaY, clientX: x, clientY: y, preventDefault() { /* */ } }),
    ptr: (t, id, x, y, button = 0) => on[`pointer${t}`]({ pointerId: id, clientX: x, clientY: y, button }),
    twice: (x, y, shiftKey = false) => on.dblclick({ clientX: x, clientY: y, shiftKey, target: null }),
  };
}
const dot = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number => a.x * b.x + a.y * b.y + a.z * b.z;
/** degrees between straight down and where the camera looks. */
const lean = (v: MoonView): number => Math.acos(Math.min(1, -dot(v.f, v.eye) / Math.hypot(v.eye.x, v.eye.y, v.eye.z))) / DEG;
/** how much the camera turned about its own line of sight between two frames. */
const roll = (a: MoonView, b: MoonView): number => Math.abs(Math.atan2(dot(b.r, a.u), dot(b.r, a.r))) / DEG;
const altKm = (v: MoonView): number => (Math.hypot(v.eye.x, v.eye.y, v.eye.z) - 1) * 1737.4;

test("OWNER 2026-12-29 (the weird turny thing): after a site visit, a zoom out and back in stays straight", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  s.h.flyToSite("apollo11", "fly"); s.run(5000);
  assert.ok(lean(s.view()) > 40, "a site is still seen leaning");
  for (let i = 0; i < 30; i++) { s.wheel(100); s.run(64); }
  assert.ok(lean(s.view()) < 0.5);
  let most = 0;
  for (let i = 0; i < 30; i++) { s.wheel(-100, 800, 380); s.run(64, () => { most = Math.max(most, lean(s.view())); }); }
  assert.ok(altKm(s.view()) < 200, `${altKm(s.view())}`);
  assert.ok(most < 0.5, `the view leaned ${most.toFixed(1)} degrees by itself on the way in`);
  s.h.dispose();
});

test("a site near the pole is reached, left and zoomed into without the view spinning", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  let last = s.view(), most = 0;
  const watch = (): void => { most = Math.max(most, roll(last, s.view())); last = s.view(); };
  s.h.flyToSite("im2", "fly"); s.run(5000, watch);
  for (let i = 0; i < 16; i++) { s.wheel(100); s.run(64, watch); }
  for (let i = 0; i < 20; i++) { s.wheel(-100, 760, 560); s.run(64, watch); }
  assert.ok(most < 4, `${most.toFixed(1)} degrees in one frame`);
  s.h.dispose();
});

test("a flight stopped half way by the wheel keeps the view it has", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  s.h.flyToSite("apollo15", "fly"); s.run(1300);
  const at = lean(s.view());      // (seen from the eye, a kept lean reads up to 3 degrees more as the ground gets flatter)
  for (let i = 0; i < 12; i++) { s.wheel(-100); s.run(64); }
  assert.ok(lean(s.view()) <= at + 4, `${at.toFixed(1)} became ${lean(s.view()).toFixed(1)}`);
  s.h.dispose();
});

test("from Earth the Moon is flown to from its lit near side, and never through the Earth", async () => {
  for (const day of [0, 7, 14, 21]) {
    const s = await rig(day);
    for (let i = 0; i < 12; i++) { s.wheel(100); s.run(64); }
    s.h.flyTo("moon");
    let nearest = Infinity;
    s.run(5000, () => { const st = s.h.getState(); if (st.flying) nearest = Math.min(nearest, st.bodies.find((b) => b.id === "earth")!.layoutDistM / 6.371e6); });
    assert.ok(nearest > 4, `day ${day}: ${nearest.toFixed(1)} Earth radii`);
    assert.ok(s.h.getState().bodies.find((b) => b.id === "moon")!.litFraction > 0.49, `day ${day}`);
    const v = s.view();
    assert.ok(v.eye.x / Math.hypot(v.eye.x, v.eye.y, v.eye.z) > -0.1, `day ${day}: over the far side`);   // body x = the middle of the near side
    s.h.dispose();
  }
});

test("two fingers closing not quite straight zoom and do not turn; a real twist does", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  for (let i = 0; i < 14; i++) { s.wheel(-100); s.run(64); }
  const pinch = (deg: number, open: number): void => {
    s.ptr("down", 1, 640, 450); s.ptr("down", 2, 800, 450);
    for (let i = 1; i <= 20; i++) { const a = (deg * DEG * i) / 20, r = 80 + (open * i) / 20; s.ptr("move", 1, 720 - r * Math.cos(a), 450 - r * Math.sin(a)); s.ptr("move", 2, 720 + r * Math.cos(a), 450 + r * Math.sin(a)); s.run(16); }
    s.ptr("up", 1, 0, 0); s.ptr("up", 2, 0, 0); s.run(200);
  };
  let v = s.view(); const high = altKm(v);
  pinch(7, 60);
  assert.ok(roll(v, s.view()) < 1, `${roll(v, s.view()).toFixed(1)}`);
  assert.ok(altKm(s.view()) < high * 0.8);
  v = s.view();
  pinch(50, 0);
  assert.ok(roll(v, s.view()) > 20, `${roll(v, s.view()).toFixed(1)}`);
  s.h.dispose();
});

// ── what a tap means, and the views a card's buttons ask for (owner, 2026-12-29) ──

const spotOf = (s: Rig, id: string) => s.h.getState().siteRects.find((x) => x.id === id)!;

test("OWNER: \"when clicking on the stuff on the moon on the text, nothing happens\": a site's name opens it like its symbol", async () => {
  for (const i of [0, 3, 6]) {
    const v = await rig();
    v.h.flyTo("moon"); v.run(5000);
    const named = v.h.getState().siteRects.filter((x) => x.label);
    assert.ok(named.length > 8, `${named.length} names on the Moon seen whole`);
    const { id, label: l } = named[i];
    v.tap(l!.x + l!.w - 2, l!.y + l!.h / 2);
    assert.deepEqual(v.said.site, [id], "the far end of the word");
    v.h.dispose();
  }
  const s = await rig();
  // low over a site too, and with a finger that lands beside the word
  s.h.flyToSite("apollo17", "fly"); s.run(6000);
  const low = spotOf(s, "apollo17");
  assert.ok(low.label, "the open site's name is always written");
  s.said.site.length = 0;
  s.tap(low.label!.x + 20, low.label!.y + low.label!.h + 8, "touch");
  assert.deepEqual(s.said.site, ["apollo17"]);
  s.h.dispose();
});

test("a tap on bare ground or empty space opens nothing and says so; on the body you are at, its card comes back", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  s.said.body.length = 0;
  const m = s.h.getState().bodies.find((b) => b.id === "moon")!;
  // a place on the disc with no site near it
  const spots = s.h.getState().siteRects;
  let free: [number, number] | null = null;
  for (let a = 0; a < 360 && !free; a += 7) for (const f of [0.3, 0.6, 0.8]) {
    const x = m.screenX + Math.cos(a * DEG) * f * m.discPx / 2, y = m.screenY + Math.sin(a * DEG) * f * m.discPx / 2;
    if (spots.every((q) => Math.hypot(q.x - x, q.y - y) > 40 && !(q.label && x > q.label.x - 10 && x < q.label.x + q.label.w + 10 && Math.abs(y - q.y) < 20))) { free = [x, y]; break; }
  }
  s.tap(...free!);
  assert.deepEqual(s.said.body, ["moon"], "seen whole, the Moon is a thing to press");
  assert.equal(s.h.getState().flying, false, "and stays where it is");
  s.h.flyToSite("luna9", "fly"); s.run(6000);
  s.said.body.length = 0; s.said.site.length = 0; s.said.empty = 0;
  s.tap(W / 2 - 300, H / 2 + 260);
  assert.deepEqual([s.said.body.length, s.said.site.length, s.said.empty], [0, 0, 1], "low over it, the ground is ground");
  s.h.dispose();
});

test("OWNER 2026-12-29 (click X on the moon card, it shoots me off the moon): no tap on the sky moves the camera", async () => {
  const s = await rig();
  for (const go of ["moon", "mars"]) {
    s.h.flyTo(go); s.run(8000);
    const seen = (): number[] => { const st = s.h.getState(), b = st.bodies.find((q) => q.id === go)!; return [b.screenX, b.screenY, b.discPx, st.distM].map(Math.round); };
    const was = seen(), st = s.h.getState();
    s.said.body.length = s.said.site.length = s.said.empty = 0;
    for (const [x, y] of [[W - 6, 6], [6, H - 6], [W - 6, H - 6]]) { s.tap(x, y, "touch"); s.run(400); }
    assert.equal(s.said.empty, 3, `${go}: each was a tap on the sky (${JSON.stringify(st.labelRects.length)} names)`);
    assert.equal(s.said.ground, undefined);
    assert.equal(s.h.getState().focusId, go);
    assert.deepEqual(seen(), was, `${go} stays where it is`);
  }
  // the second half of a double tap on a card's X is not for what lies under the card
  s.h.flyTo("moon"); s.run(8000);
  const m = s.h.getState().bodies.find((b) => b.id === "moon")!;
  s.h.setPadding({ left: 0, top: 0, right: 0, bottom: 200 });
  s.said.body.length = s.said.site.length = s.said.empty = 0;
  s.tap(m.screenX, m.screenY); s.run(200);
  assert.deepEqual([s.said.body.length, s.said.site.length, s.said.empty], [0, 0, 0]);
  // low over it, the ground says whose it is, so the page can bring its card back
  s.h.flyToSite("luna9", "fly"); s.run(8000);
  s.tap(W / 2 - 300, H / 2 + 200);
  assert.equal(s.said.ground, "moon");
  s.h.dispose();
});

test("Fly to, Inspect and Orbit are three views of a site, and a hand on the camera ends them", async () => {
  const s = await rig();
  s.h.flyToSite("apollo11", "fly"); s.run(6000);
  const far = altKm(s.view());
  assert.equal(s.h.getState().view, "fly");
  s.h.flyToSite("apollo11", "inspect"); s.run(6000);
  assert.ok(altKm(s.view()) < far / 20, `${altKm(s.view()).toFixed(2)} km up`);
  assert.equal(s.h.getState().view, "inspect");
  s.h.flyToSite("apollo11", "orbit"); s.run(6000);
  const h0 = s.h.getState().headingDeg; s.run(5000);
  const turned = ((s.h.getState().headingDeg - h0 + 540) % 360) - 180;
  assert.ok(turned > 25 && turned < 35, `${turned.toFixed(1)} degrees in five seconds`);
  // (the view turns about the lander's middle, so the site's own point on the ground sits a little under it)
  const low = (): { x: number; y: number } => { const p = spotOf(s, "apollo11"); return { x: Math.abs(p.x - W / 2), y: p.y - H / 2 }; };
  assert.ok(low().x < 12 && low().y >= 0 && low().y < 130, `the site stays in the middle: ${JSON.stringify(low())}`);
  s.wheel(-100, 200, 200); s.run(600);
  assert.equal(s.h.getState().view, "orbit", "a zoom goes on circling");
  assert.ok(low().x < 12 && low().y >= 0 && low().y < 160, "and is toward the site, wherever the mouse is");
  s.ptr("down", 1, 700, 400); for (let i = 1; i < 8; i++) { s.ptr("move", 1, 700 + 6 * i, 400); s.run(16); } s.ptr("up", 1, 0, 0);
  s.run(1500);
  const stop = s.h.getState().headingDeg; s.run(2000);
  assert.equal(s.h.getState().view, null);
  assert.ok(Math.abs(s.h.getState().headingDeg - stop) < 0.01, "a drag stops it");
  assert.deepEqual(s.said.views, ["fly", "inspect", "orbit", null]);
  s.h.dispose();
});

test("a planet can be circled too, and it stays in the middle", async () => {
  const s = await rig();
  s.h.flyTo("saturn", "orbit"); s.run(6000);
  const at = () => s.h.getState().bodies.find((b) => b.id === "saturn")!;
  const lit = at().litFraction; s.run(15_000);
  assert.ok(Math.abs(at().litFraction - lit) > 0.1, "seen from another side");
  assert.ok(Math.hypot(at().screenX - W / 2, at().screenY - H / 2) < 2);
  s.h.dispose();
});

test("with a card open the view's middle is the middle of what it leaves free, and zooming holds the ground there too", async () => {
  const s = await rig();
  s.h.flyToSite("apollo15", "fly"); s.run(6000);
  s.h.setPadding({ left: 0, right: 0, top: 0, bottom: 400 }); s.run(1500);      // a phone's sheet
  assert.deepEqual(s.h.getState().middle, { x: 0, y: -200 });
  let p = spotOf(s, "apollo15");
  assert.ok(Math.hypot(p.x - W / 2, p.y - (H / 2 - 200)) < 12, `${p.x},${p.y}`);
  assert.ok(Math.abs(s.view().cy - (H / 2 - 200)) < 1, "the Moon itself is drawn about it");
  for (let i = 0; i < 6; i++) { s.wheel(-100, p.x, p.y); s.run(300); }
  const q = spotOf(s, "apollo15");
  assert.ok(Math.hypot(q.x - p.x, q.y - p.y) < 14, `the site went ${Math.hypot(q.x - p.x, q.y - p.y).toFixed(0)} px from the cursor`);
  // home again: the live map has a middle of its own
  s.h.flyHome(); s.run(3000);
  p = s.h.getState().siteRects[0];
  assert.deepEqual(s.h.getState().middle, { x: 0, y: 0 });
  s.h.dispose();
});

test("the credit line is told once per change, not once per frame, and keeps the notice Kaguya's owners ask for", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(8000);
  assert.ok(s.said.captions.length > 0 && s.said.captions.length < 6, `${s.said.captions.length} times`);
  const c = s.said.captions.at(-1)!;
  assert.ok(c.credits.some((x) => x.short === "©JAXA/SELENE"));
  assert.ok(c.squeezePct >= 0 && c.sizeTimes >= 1);
  s.h.dispose();
});

// ── the map's own controls out in space (owner, 2026-12-29: "i want the same controls in space vs the moon idk if the
//    compass still works as we're in space and are not using the Earth as a reference") ──

/** where the Moon's own north points on the screen, degrees clockwise from up: from the camera the Moon was drawn with. */
const northOnScreen = (v: MoonView): number => {
  const l = Math.hypot(v.eye.x, v.eye.y, v.eye.z), up = dot(v.u, v.eye) / l;
  const ahead = { x: v.u.x - v.eye.x / l * up, y: v.u.y - v.eye.y / l * up, z: v.u.z - v.eye.z / l * up };
  return Math.atan2(v.r.z, ahead.z / Math.hypot(ahead.x, ahead.y, ahead.z)) / DEG;
};
const off = (a: number, b: number): number => Math.abs(((a - b + 540) % 360) - 180);

test("the compass shows the Moon's own north, turns with the view, and a press puts north up", async () => {
  let dial: [number | null, string] = [null, ""];
  const s = await rig(0, { onTurn: (b, name) => { dial = [b, name]; } });
  s.h.flyTo("moon"); s.run(6000);
  assert.equal(dial[1], "Moon");
  assert.ok(off(dial[0]!, 0) < 0.2, `arrives north up: ${dial[0]}`);
  s.h.buttons.rotateBy(75); s.run(2000);
  assert.ok(off(dial[0]!, 75) < 0.2, `${dial[0]}`);
  assert.ok(off(northOnScreen(s.view()), -75) < 0.3, "and that is where north is in the picture");
  s.h.flyToSite("apollo17", "fly"); s.run(6000);
  for (const [dx, dy] of [[-300, 40], [120, 260], [80, -500]]) {
    s.ptr("down", 1, 700, 400); for (let i = 1; i <= 20; i++) { s.ptr("move", 1, 700 + dx * i / 20, 400 + dy * i / 20); s.run(16); } s.ptr("up", 1, 0, 0); s.run(1500);
    assert.ok(off(-northOnScreen(s.view()), dial[0]!) < 0.6, `dial ${dial[0]}, picture ${-northOnScreen(s.view())}`);
  }
  s.h.buttons.rotateBy(-140); s.run(1500);
  s.h.buttons.faceBearing(0); s.run(2500);
  assert.ok(off(northOnScreen(s.view()), 0) < 0.3, `${northOnScreen(s.view())}`);
  s.h.dispose();
});

test("at a planet it is the planet's north; where none is known it steps aside; on the way it is the one you fly to", async () => {
  let dial: [number | null, string] = [null, ""];
  const s = await rig(0, { onTurn: (b, name) => { dial = [b, name]; } });
  assert.equal(dial[1], "Earth");
  s.h.flyTo("saturn"); s.run(6000);
  assert.equal(dial[1], "Saturn");
  assert.ok(Math.abs(dial[0]!) > 3 && Math.abs(dial[0]!) < 30, `Saturn leans against the orbits: ${dial[0]}`);
  s.h.buttons.faceBearing(0); s.run(2500);
  assert.ok(off(dial[0]!, 0) < 0.2, "a press stands it up");
  s.h.flyTo("uranus"); s.run(500);
  assert.equal(dial[1], "Uranus");
  s.run(6000);
  s.h.flyTo("io"); s.run(6000);
  assert.equal(dial[1], "Io");
  s.h.dispose();
});

test("every button works at a planet, at the Moon seen whole and low over a site", async () => {
  const s = await rig();
  for (const go of [() => s.h.flyTo("saturn"), () => s.h.flyTo("moon"), () => s.h.flyToSite("apollo15", "fly")]) {
    go(); s.run(6000);
    const b = s.h.buttons, st = () => s.h.getState();
    const eye = () => JSON.stringify([st().distM, st().tiltDeg, st().headingDeg, st().bodies.find((x) => x.id === st().focusId)!.litFraction, st().bodies.find((x) => x.id === "sun")!.screenX, st().bodies.find((x) => x.id === "sun")!.behind]);
    const hold = (f: () => void) => { for (let i = 0; i < 30; i++) { f(); s.run(16); } s.run(1500); };
    let was = eye(), d = st().distM;
    hold(() => b.zoomBy(-0.02)); assert.ok(st().distM < d, "zoom in"); d = st().distM;
    hold(() => b.zoomBy(0.03)); assert.ok(st().distM > d, "zoom out");
    was = eye(); hold(() => b.rotateBy(1)); assert.notEqual(eye(), was, "turn");
    was = eye(); hold(() => b.tiltBy(-1)); hold(() => b.tiltBy(1.5)); assert.notEqual(eye(), was, "tilt");
    was = eye(); hold(() => b.panBy(-7, 0)); assert.notEqual(eye(), was, "pan");
    const rest = eye(); s.run(3000); assert.equal(eye(), rest, "and it comes to rest");
  }
  assert.ok(s.h.getState().tiltDeg > 20, "low over the ground a tilt leans");
  s.h.dispose();
});

test("the mouse and the fingers do what they do on the map: right button turns and tilts, two fingers up tilt, a double click steps in", async () => {
  for (const id of ["moon", "mars", "jupiter"]) {
    const s = await rig();
    s.h.flyTo(id); s.run(6000);
    const h0 = s.h.getState().headingDeg;
    s.ptr("down", 1, 700, 450, 2); for (let i = 1; i <= 25; i++) { s.ptr("move", 1, 700 + 2 * i, 450, 2); s.run(16); } s.ptr("up", 1, 0, 0);
    assert.ok(off(s.h.getState().headingDeg - h0, 40) < 3, `${id}: 50 px is 40 degrees, as on the map (${(s.h.getState().headingDeg - h0).toFixed(1)})`);
    const d = s.h.getState().distM; s.twice(W / 2, H / 2); s.run(1500);
    const R = s.h.getState().bodies.find((b) => b.id === id)!, back = s.h.getState().distM;
    assert.ok(back < d * 0.75, `${id}: a double click goes in`);
    s.twice(W / 2, H / 2, true); s.run(1500);
    assert.ok(s.h.getState().distM > back * 1.2, `${id}: with Shift, out`);
    assert.ok(Math.hypot(R.screenX - W / 2, R.screenY - H / 2) < 5, `${id}: still in the middle`);
    s.h.dispose();
  }
  const s = await rig();
  s.h.flyToSite("apollo12", "fly"); s.run(6000); s.h.buttons.tiltBy(-90); s.run(2000);
  assert.ok(s.h.getState().tiltDeg < 1);
  s.ptr("down", 1, 650, 600); s.ptr("down", 2, 790, 600);
  for (let i = 1; i <= 20; i++) { s.ptr("move", 1, 650, 600 - 5 * i); s.ptr("move", 2, 790, 600 - 5 * i); s.run(16); }
  s.ptr("up", 1, 0, 0); s.ptr("up", 2, 0, 0);
  assert.ok(s.h.getState().tiltDeg > 30, `${s.h.getState().tiltDeg}`);
  s.h.dispose();
});

test("a double click on a body is one flight, not a flight and a zoom that ends it", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(6000);
  for (let i = 0; i < 14; i++) { s.wheel(100); s.run(64); }
  const l = s.h.getState().labelRects.find((x) => x.id !== "moon" && x.id !== "earth")!;
  s.tap(l.x + 4, l.y + 7); s.run(100); s.tap(l.x + 4, l.y + 7); s.twice(l.x + 4, l.y + 7); s.run(7000);
  assert.equal(s.h.getState().focusId, l.id);
  assert.equal(s.h.getState().view, "fly", "it arrived");
  s.h.dispose();
});

test("a map turned before it leaves for space stays turned, both ways through the seam", async () => {
  let roll = NaN, handed: number | null = null;
  const seam = { zoom: 1, minZoom: 0, centerLatDeg: 35, centerLonDeg: -80 };
  const s = await rig(0, { bearingDeg: 40, applyEarthAnchor: (a) => { if (a?.visible) roll = a.rollDeg; }, onExitToMap: (b) => { handed = b; }, getMapSeam: () => seam });
  assert.ok(off(roll, -40) < 0.01, `the first picture is the map's own: ${roll}`);
  let last = roll, most = 0;
  const watch = (): void => { most = Math.max(most, off(roll, last)); last = roll; };
  for (let i = 0; i < 10; i++) { s.wheel(100); s.run(64, watch); }
  for (let i = 0; i < 40 && handed === null; i++) { s.wheel(-100); s.run(64, watch); }
  assert.ok(handed !== null && off(handed, 40) < 0.01, `${handed}`);
  assert.ok(off(roll, -40) < 0.6, `${roll}`);
  assert.ok(most < 4, `${most.toFixed(1)} degrees in one frame`);
  s.h.dispose();
});

test("a press in the middle of a flight keeps the turn the picture has", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(6000);
  s.h.buttons.rotateBy(60); s.run(1500);
  s.h.flyTo("jupiter"); s.run(700);
  // where every body in view stands, seen from the one flown to
  const places = () => { const b = s.h.getState().bodies, o = b.find((x) => x.id === "jupiter")!; return new Map(b.filter((x) => !x.behind && Math.hypot(x.screenX, x.screenY) < 4000).map((x) => [x.id, Math.atan2(x.screenY - o.screenY, x.screenX - o.screenX) / DEG] as const)); };
  const a = places();
  s.h.buttons.zoomBy(0.0001); s.run(16);
  assert.equal(s.h.getState().flying, false);
  const b = places();
  let seen = 0;
  a.forEach((deg, id) => { if (id !== "jupiter" && b.has(id)) { seen++; assert.ok(off(deg, b.get(id)!) < 25, `${id} swung ${off(deg, b.get(id)!).toFixed(0)} degrees`); } });
  assert.ok(seen > 0);
  s.h.dispose();
});

// ── the craft far from Earth (craftLayer.ts, deepSpace.ts) ──
const craftRows = (r: number, periodH: number, from: number, to: number, stepS: number): number[][] => {
  const w = (2 * Math.PI) / (periodH * 3600), rows: number[][] = [];
  for (let s = from; s <= to; s += stepS) rows.push([s, r * Math.cos(w * s), r * Math.sin(w * s), 0, -r * w * Math.sin(w * s), r * w * Math.cos(w * s), 0]);
  return rows;
};
const far = async (size?: [number, number]): Promise<Rig> => {
  const t0 = Date.UTC(2026, 11, 29, 16), D = 86_400;
  const craft = {
    webb: { t0, gotAt: t0, rows: craftRows(1.5e6, 24 * 180, -90 * D, 90 * D, D) },
    lro: { t0, gotAt: t0, rows: craftRows(1840, 1.97, -7200, 2 * D, 600) },
    voyager1: { t0, gotAt: t0, rows: [[-300 * D, 2.4e10, 0, 5e9, 16, 0, 3], [300 * D, 2.4e10 + 16 * 600 * D, 0, 5e9 + 3 * 600 * D, 16, 0, 3]] },
  };
  const s = await rig(0, { loadCraft: async () => ({ source: "NASA/JPL Horizons", craft, missing: {} }) } as Partial<SpaceFrameOptions>, size);
  await new Promise((f) => setImmediate(f));
  s.run(200);
  return s;
};
const spot = (s: Rig, id: string) => s.h.getState().craftSpots.find((c) => c.id === id);

test("craft far from Earth: close to the Earth they are counted in its name, farther out each has its symbol and its name", async () => {
  const s = await far();
  s.h.flyTo("sun"); s.run(6000);
  for (let i = 0; i < 70; i++) { s.wheel(100); s.run(64); }
  assert.ok(spot(s, "voyager1")?.label, "Voyager 1 stands on its own");
  assert.equal(spot(s, "webb"), undefined, "Webb is a pixel from the Earth from here");
  s.h.flyTo("webb"); s.run(7000);
  const st = s.h.getState();
  assert.equal(st.focusId, "webb");
  assert.ok(spot(s, "webb")?.label);
  assert.equal(spot(s, "lro"), undefined, "the Moon craft are in the Moon's name");
  assert.ok(!st.bodies.some((b) => b.id === "webb"), "a craft is not a body with a disc");
  const earth = st.bodies.find((b) => b.id === "earth")!;
  assert.ok(!earth.behind && Math.abs(earth.screenX - W / 2) < W / 2, "the Earth is in the picture behind it");
  s.h.dispose();
});

test("OWNER 2026-12-29 (the phone): on a narrow screen no name is cut by the edge while another side of its symbol has room", async () => {
  const [w, h] = [360, 780], s = await far([w, h]);
  let seen = 0;
  for (const id of ["moon", "webb", "mars", "jupiter", "sun"]) {
    s.h.flyTo(id); s.run(7000);
    for (let i = 0; i < 24; i++) {
      s.wheel(100); s.run(96);
      const st = s.h.getState(), names = [...st.labelRects, ...st.siteRects.flatMap((r) => (r.label ? [r.label] : [])), ...st.craftSpots.flatMap((c) => (c.label ? [c.label] : []))];
      for (const n of names) {
        seen++;
        const whole = n.x >= 0 && n.x + n.w <= w, tight = n.w > w / 2 - 20;   // a long word in the middle of the screen has no side that holds it
        assert.ok(whole || tight || n.y < 14 || n.y > h - 28 || n.x > w - 14 || n.x + n.w < 14, `${id} ${i}: ${JSON.stringify(n)}`);
      }
    }
  }
  assert.ok(seen > 200, `${seen} names`);
  s.h.dispose();
});

test("a craft is opened by its symbol and by its name, like a landing site, and its card has the figures", async () => {
  const s = await far();
  s.h.flyTo("moon"); s.run(6000);
  const l = spot(s, "lro");
  assert.ok(l, "LRO is over the Moon");
  s.said.body.length = 0;
  s.tap(l!.x, l!.y); s.run(6000);
  assert.deepEqual(s.said.body, ["lro"]);
  assert.equal(s.h.getState().focusId, "lro");
  const c = s.h.getCraftCard("lro")!.card;
  assert.equal(c.title, "LRO");
  assert.match(String(c.stats[0].value), /^2\d\d,000 mi$/);
  assert.equal(s.h.getCraftCard("moon"), null);
  // it moves by a pixel in seconds here: the page is told to look again sooner than once a minute
  assert.ok(s.h.getState().tickMs < 20_000, `${s.h.getState().tickMs}`);
  s.h.dispose();
});

test("craft: the switch takes them all away, and so does a time NASA has no positions for", async () => {
  const s = await far();
  s.h.flyTo("webb"); s.run(7000);
  assert.ok(spot(s, "webb"));
  s.h.setCraftOn(false); s.run(300);
  assert.equal(s.h.getState().craftSpots.length, 0);
  s.h.setCraftOn(true); s.run(300);
  assert.ok(spot(s, "webb"));
  s.h.setTime(Date.UTC(2027, 5, 1)); s.run(300);
  assert.equal(spot(s, "webb"), undefined);
  assert.match(s.h.getCraftCard("webb")!.card.body!, /not drawn at the time you have set/);
  s.h.dispose();
});

test("OWNER 2026-12-29 (3d render of the rover and the landers): Inspect goes beside the lander, and finer ground arriving later does not bury the camera", async () => {
  const { craftSizeM, liftM, siteCraft } = await import("./moonCraft.ts");
  const c = siteCraft("apollo11")!, size = craftSizeM(c), lift = liftM(c.lon, c.lat);
  const away = (v: MoonView, h: number): number => { const n = Math.hypot(v.eye.x, v.eye.y, v.eye.z); return (n - 1) * 1_737_400 - h; };
  try {
    ground.m = -1900; const s = await rig();
    s.h.flyToSite("apollo11", "inspect"); s.run(2000);
    ground.m = -1880; s.run(5000);                                          // it comes in under way
    const up = away(s.view(), ground.m);
    assert.ok(up > lift && up < lift + size * 2.4, `${up.toFixed(1)} m over the ground`);
    assert.ok(lean(s.view()) > 60, "looking across the ground at it");
    ground.m = -1893; ground.tell(); s.run(400);                                           // and again once there
    assert.ok(Math.abs(away(s.view(), ground.m) - up) < 0.5, `${away(s.view(), ground.m).toFixed(1)} m, was ${up.toFixed(1)}`);
    for (let i = 0; i < 60; i++) { s.wheel(-100); s.run(64); }
    assert.ok(away(s.view(), ground.m) > 1, "never into the ground");
    for (let i = 0; i < 60; i++) { s.wheel(100); s.run(64); }
    assert.ok(altKm(s.view()) > 50, `and out again: ${altKm(s.view()).toFixed(3)} km`);
    s.h.dispose();
  } finally { ground.m = 0; }
});

test("a lander seen big has its name over it, and a tap anywhere on it opens its card", async () => {
  try {
    const s = await rig();
    s.h.flyToSite("apollo11", "inspect"); s.run(7000);
    const small = spotOf(s, "apollo11");
    ground.tall = 200; s.run(100); s.h.render();
    const big = spotOf(s, "apollo11");
    assert.ok(big.y < small.y - 60, "the spot is the craft's middle and not its feet");
    s.said.site.length = 0; s.tap(big.x + 60, big.y - 40);
    assert.deepEqual(s.said.site, ["apollo11"]);
    s.h.dispose();
  } finally { ground.tall = 0; }
});

test("the Moon seen whole: no two names lie over each other or over a symbol, and the Moon does not write its own name over them", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(6000);
  const st = s.h.getState(), named = st.siteRects.filter((r) => r.label);
  assert.ok(named.length >= 15, `${named.length} names`);
  const meet = (a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }): boolean => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
  for (const a of named) for (const b of st.siteRects) {
    if (a.id === b.id) continue;
    if (b.label) assert.ok(!meet(a.label!, b.label), `${a.id} over ${b.id}`);
    assert.ok(!meet(a.label!, { x: b.x - 8, y: b.y - 8, w: 16, h: 16 }), `${a.id} over the symbol of ${b.id}`);
  }
  assert.ok(!st.labelRects.some((l) => l.id === "moon"));
  for (const l of st.labelRects) for (const b of named) assert.ok(!meet(l, b.label!), `${l.id} over ${b.id}`);
  const a = named.find((r) => r.id === "apollo11") ?? named[0];
  s.said.site.length = 0; s.tap(a.label!.x + a.label!.w / 2, a.label!.y + 7);
  assert.deepEqual(s.said.site, [a.id], "whichever side it is on, the name opens the card");
  s.h.dispose();
});

// ── Mars: the same ground, controls and sites as the Moon (owner, 2026-12-29: "then what about mars") ──
const marsKm = (v: MoonView): number => (Math.hypot(v.eye.x, v.eye.y, v.eye.z) - 1) * 3396.19;
const marsIds = new Set(MARS_SITES.map((x) => x.id));

test("OWNER 2026-12-29 (then what about mars): a rover is flown to on its lit side, north up, and its name opens it", async () => {
  let dial: [number | null, string] = [null, ""];
  const s = await rig(0, { onTurn: (b, name) => { dial = [b, name]; } });
  s.h.flyTo("mars"); s.run(6000);
  assert.equal(dial[1], "Mars");
  assert.ok(off(dial[0]!, 0) < 0.3, `arrives with Mars's own north up: ${dial[0]}`);
  assert.ok(s.h.getState().bodies.find((b) => b.id === "mars")!.litFraction > 0.6, "on the side the Sun lights");
  assert.ok(s.h.getState().siteRects.length > 3 && s.h.getState().siteRects.every((r) => marsIds.has(r.id)), "its own sites, not the Moon's");
  s.h.flyToSite("curiosity", "fly"); s.run(7000);
  const p = spotOf(s, "curiosity");
  assert.ok(Math.hypot(p.x - W / 2, p.y - H / 2) < 12, `${p.x},${p.y}`);
  assert.ok(off(northOnScreen(s.view()), 0) < 1);
  assert.ok(marsKm(s.view()) > 5 && marsKm(s.view()) < 400, `${marsKm(s.view()).toFixed(1)} km up`);
  assert.equal(s.h.getState().nearId, "mars");
  s.h.dispose();
});

test("Inspect after Fly to ends as far from the rover as Inspect alone, though finer ground came in while the view stood still", async () => {
  const { craftSizeM, liftM, siteCraft } = await import("./moonCraft.ts"), { MARS_SET } = await import("./marsCraft.ts");
  const c = siteCraft("curiosity", MARS_SET)!, size = craftSizeM(c, MARS_SET), lift = liftM(c.lon, c.lat, MARS_SET);
  const up: number[] = [];
  try {
    for (const change of [0, -5]) {
      ground.m = -3000; const s = await rig();
      s.h.flyToSite("curiosity", "fly"); s.run(8000);
      ground.m += change;                                                // no frame is drawn between this and the press
      s.h.flyToSite("curiosity", "inspect"); s.run(7000);
      up.push(marsKm(s.view()) * 1000 - ground.m);
      s.h.dispose();
    }
    assert.ok(Math.abs(up[0] - up[1]) < 0.2, `${up.map((x) => x.toFixed(2))} m`);
    assert.ok(up[0] > lift && up[0] < lift + size * 2.4);
  } finally { ground.m = 0; }
});

test("on Mars Inspect goes as low as the pictures are sharp and no lower where nothing stands, and Orbit circles the site", async () => {
  const s = await rig();
  s.h.flyToSite("schiaparelli", "inspect"); s.run(7000);
  const low = marsKm(s.view());
  assert.ok(low > 0.3 && low < 60, `${low.toFixed(2)} km up`);
  for (let i = 0; i < 40; i++) { s.wheel(-300); s.run(120); }
  assert.ok(marsKm(s.view()) > 0.3, `never into the ground: ${marsKm(s.view()).toFixed(3)} km`);
  s.h.flyToSite("schiaparelli", "orbit"); s.run(6000);
  const h0 = s.h.getState().headingDeg; s.run(4000);
  assert.ok(off(s.h.getState().headingDeg, h0) > 15);
  s.h.dispose();
});

test("OWNER 2026-12-29 (3d render of the rovers): on Mars Inspect stands beside the rover, on its slope, and the ground rising into place does not lift the camera off it", async () => {
  const { craftSizeM, liftM, siteCraft } = await import("./moonCraft.ts"), { MARS_SET } = await import("./marsCraft.ts");
  const c = siteCraft("perseverance", MARS_SET)!, size = craftSizeM(c, MARS_SET), lift = liftM(c.lon, c.lat, MARS_SET);
  const away = (v: MoonView): number => marsKm(v) * 1000 - ground.m;
  try {
    ground.m = 0; const s = await rig();
    s.h.flyToSite("perseverance", "inspect"); s.run(1000);
    // its map comes in under way: 2 km in half a second, and every question gets a newer answer
    let asked = 0; const deep = -1900;
    Object.defineProperty(ground, "m", { configurable: true, enumerable: true, get: () => Math.max(deep, -asked++ * 4), set() { /* */ } });
    s.run(6000);
    const up = away(s.view());
    assert.ok(up > lift && up < lift + size * 2.4, `${up.toFixed(1)} m over the ground`);
    assert.ok(lean(s.view()) > 60);
    for (let i = 0; i < 60; i++) { s.wheel(-100); s.run(64); }
    assert.ok(away(s.view()) > 1, "never into the ground");
    s.h.dispose();
  } finally { Object.defineProperty(ground, "m", { configurable: true, enumerable: true, writable: true, value: 0 }); }
});

test("only one ground is held at a time: at Mars the Moon's pictures are let go, and the other way round", async () => {
  const log: string[] = [];
  const stand = (id: string) => () => (log.push(`+${id}`), { ready: true, canvas: { width: 1, height: 1 }, heightM: () => 0, standing: () => 0, credits: () => [], stats: () => ({}), dispose() { log.push(`-${id}`); }, resize() { /* */ }, render: () => false });
  const s = await rig(0, { mountMoon: stand("moon") as never, mountMars: stand("mars") as never });
  s.run(500);
  assert.ok(!log.includes("+mars"), `far from Mars nothing of it is loaded: ${log}`);
  s.h.flyTo("moon"); s.run(6000);
  s.h.flyTo("mars"); s.run(7000);
  assert.deepEqual(log, ["+moon", "+mars", "-moon"], "Mars starts loading as the flight leaves");
  s.h.flyTo("moon"); s.run(7000);
  assert.deepEqual(log.slice(3), ["+moon", "-mars"]);
  s.h.dispose();
  assert.equal(log.filter((x) => x[0] === "+").length, log.filter((x) => x[0] === "-").length, "and all of it goes when space closes");
});
test("OWNER 2026-12-29 (it takes me a while to get down to the render): one tap on a site goes down to the lander, and Rover goes to the parked rover", async () => {
  const { MOON_CRAFT, craftSizeM, groundOffsetM, parkedRover, siteCraft } = await import("./moonCraft.ts"), { MARS_SET } = await import("./marsCraft.ts");
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  const off = (c: { lon: number; lat: number }): number => {
    const e = s.view().eye, l = Math.hypot(e.x, e.y, e.z), f = s.view().f;
    // the point the camera looks at on the sphere
    const b = dot(e, f), t = -b - Math.sqrt(Math.max(0, b * b - (l * l - 1))), g = { x: e.x + f.x * t, y: e.y + f.y * t, z: e.z + f.z * t };
    const o = groundOffsetM(c.lon, c.lat, Math.atan2(g.y, g.x) / DEG, Math.asin(g.z) / DEG);
    return Math.hypot(o.e, o.n);
  };
  const spot = spotOf(s, "apollo15");
  s.tap(spot.x, spot.y);
  assert.equal(ground.warmed, "nasa_lm", "its model is asked for as the flight starts");
  s.run(6000);
  assert.equal(s.h.getState().view, "inspect");
  assert.ok(off(siteCraft("apollo15")!) < 15, `${off(siteCraft("apollo15")!).toFixed(0)} m from the lander`);
  for (const id of ["apollo15", "apollo16", "apollo17", "change3"]) {
    const r = parkedRover(id)!;
    s.h.flyToSite(id, "rover"); s.run(6000);
    assert.equal(s.h.getState().view, "rover");
    assert.equal(ground.warmed, r.model);
    assert.ok(off(r) < 12, `${id}: ${off(r).toFixed(0)} m from the rover`);
    assert.ok(altKm(s.view()) * 1000 < craftSizeM(r) * 6, `${(altKm(s.view()) * 1000).toFixed(0)} m up`);
  }
  // Mars's own rovers are gone to the same way
  s.h.flyToSite("curiosity"); s.run(9000);
  assert.equal(s.h.getState().view, "inspect");
  assert.equal(ground.warmed, siteCraft("curiosity", MARS_SET)!.model);
  // a site with nothing standing, or no rover: the view over it, or the lander
  const bare = LUNAR_SITES.find((x) => !MOON_CRAFT.some((c) => c.site === x.id))!;
  s.h.flyToSite(bare.id); s.run(6000);
  assert.equal(s.h.getState().view, "fly");
  s.h.flyToSite("apollo11", "rover"); s.run(6000);
  assert.equal(s.h.getState().view, "inspect");
  s.h.dispose();
});
