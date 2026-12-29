import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  surfacePixelRatio,
  classifyDevice, govInit, govStep, median,
  setOverloaded, isOverloaded, overloadFromState,
  GOV_OVERLOAD_MS, GOV_OVERLOAD_HOLD_MS, GOV_COOLDOWN_MS, GOV_STRETCH_GRACE_MS,
  GOV_BOOT_GRACE_MS, GOV_TRIAL_MS, GOV_FUTILE_MS, GOV_SHARP_HOLD_MS, DEVICE_NOTES, deviceNoteLines, type GovState,
  isFragileGpu,
} from "./deviceTier";

const RES_HOLD = GOV_OVERLOAD_HOLD_MS + GOV_STRETCH_GRACE_MS; // resolution waits out the tick-stretch grace

// ── classifyDevice ──────────────────────────────────────────────────────────

test("software renderers are minimal tier, ratio capped at 1", () => {
  for (const r of [
    "Google SwiftShader",
    "ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)...)",
    "llvmpipe (LLVM 15.0.7, 256 bits)",
    "Microsoft Basic Render Driver",
  ]) {
    const t = classifyDevice({ renderer: r, devicePixelRatio: 2 });
    assert.equal(t.tier, "minimal", r);
    assert.equal(t.pixelRatioCap, 1, r);
    assert.ok(t.reasons.length >= 1);
  }
});

test("old integrated GPUs are reduced tier, capped at 1.5", () => {
  const t = classifyDevice({ renderer: "ANGLE (Intel, Intel(R) HD Graphics 520 Direct3D11)", devicePixelRatio: 2 });
  assert.equal(t.tier, "reduced");
  assert.equal(t.pixelRatioCap, 1.5);
});

test("low memory or very few cores reduce the tier", () => {
  const lowMem = classifyDevice({ renderer: "NVIDIA GeForce RTX 3060", deviceMemoryGB: 4, devicePixelRatio: 2 });
  assert.equal(lowMem.tier, "reduced");
  const lowCores = classifyDevice({ renderer: "NVIDIA GeForce RTX 3060", cores: 2, devicePixelRatio: 2 });
  assert.equal(lowCores.tier, "reduced");
});

test("capable hardware is full tier, capped at 2 even on 3x displays", () => {
  const t = classifyDevice({ renderer: "Apple M2", deviceMemoryGB: 16, cores: 8, devicePixelRatio: 3 });
  assert.equal(t.tier, "full");
  assert.equal(t.pixelRatioCap, 2);
  assert.equal(t.reasons.length, 0);
});

test("reduced cap never exceeds the actual device ratio", () => {
  const t = classifyDevice({ renderer: "Intel(R) UHD Graphics 400", devicePixelRatio: 1 });
  assert.equal(t.pixelRatioCap, 1);
});

test("modern UHD 620+ integrated graphics is NOT flagged weak", () => {
  const t = classifyDevice({ renderer: "ANGLE (Intel, Intel(R) UHD Graphics 620 Direct3D11)", devicePixelRatio: 2 });
  assert.equal(t.tier, "full");
});

// ── governor ────────────────────────────────────────────────────────────────

const T0 = GOV_BOOT_GRACE_MS; // the first load is behind us
/** hold one frame time for `ms`, read every 2 s as the page does; the decisions that changed the ratio */
function hold(st: GovState, frameMs: number, from: number, ms: number) {
  const steps: { at: number; ratio: number; why?: string }[] = [];
  for (let t = from; t <= from + ms; t += 2_000) {
    const d = govStep(st, frameMs, t);
    st = d.state;
    if (d.apply !== undefined) steps.push({ at: t - from, ratio: d.apply, why: d.why });
  }
  return { st, steps, end: from + ms };
}

test("a minute under ~11 fps, with the other levers already in, is what it takes to give up sharpness", () => {
  const h = hold(govInit(2, 0), 200, T0, RES_HOLD);
  assert.deepEqual(h.steps, [{ at: RES_HOLD, ratio: 1.75, why: "overload" }]);
  assert.ok(RES_HOLD >= 60_000);
});

test("a momentary spike does NOT step down (hold requirement)", () => {
  let h = hold(govInit(2, 0), 200, T0, RES_HOLD - 4_000);
  h = hold(h.st, 20, h.end + 2_000, 0);
  h = hold(h.st, 200, h.end + 2_000, RES_HOLD - 2_000); // the overload clock restarts
  assert.deepEqual(h.steps, []);
});

test("the first load never lowers the sharpness, however slow it is", () => {
  assert.deepEqual(hold(govInit(2, 0), 900, 0, GOV_BOOT_GRACE_MS - 2_000).steps, []);
});

test("a step that does not help is taken back, and not tried again for ten minutes", () => {
  const h = hold(govInit(1.5, 0), 200, T0, RES_HOLD + GOV_TRIAL_MS + GOV_FUTILE_MS - 4_000);
  assert.deepEqual(h.steps, [
    { at: RES_HOLD, ratio: 1.25, why: "overload" },
    { at: RES_HOLD + GOV_TRIAL_MS, ratio: 1.5, why: "no help" },
  ]);
});

test("a step that helps stays, and a map still drowning goes on down to the floor of 1", () => {
  let h = hold(govInit(1.5, 0), 400, T0, RES_HOLD); // -> 1.25
  h = hold(h.st, 200, h.end + 2_000, RES_HOLD);
  assert.equal(h.st.ratio, 1);
  h = hold(h.st, 120, h.end + 2_000, 4 * RES_HOLD);
  assert.deepEqual(h.steps, []);
});

test("sharpness comes back in one step once the map runs well enough, never above the ceiling", () => {
  let h = hold(govInit(1.5, 0), 400, T0, RES_HOLD);
  h = hold(h.st, 200, h.end + 2_000, RES_HOLD); // -> 1
  // 40 ms is 25 fps: under the old rule this map stayed soft for good
  h = hold(h.st, 40, h.end + 2_000, 10 * GOV_SHARP_HOLD_MS);
  assert.equal(h.steps.length, 1);
  assert.equal(h.steps[0].ratio, 1.5);
  assert.equal(h.steps[0].why, "sharp again");
  assert.ok(h.steps[0].at <= GOV_SHARP_HOLD_MS + 2 * GOV_COOLDOWN_MS);
});

test("no flapping: each return to full sharpness needs a longer hold than the last", () => {
  let st = govInit(1.5, 0);
  let t = T0;
  const waits: number[] = [];
  for (let k = 0; k < 3; k++) {
    let h = hold(st, 200, t, RES_HOLD + 2_000);
    h = hold(h.st, 40, h.end + 2_000, 300_000);
    waits.push(h.steps[0].at);
    st = h.st; t = h.end + 2_000;
  }
  assert.ok(waits[1] > waits[0] && waits[2] > waits[1], waits.join());
});

test("between-band readings reset both trend clocks", () => {
  let st = govInit(2, 0);
  let d = govStep(st, 200, 20_000);
  d = govStep(d.state, 60, 21_000); // between calm and overload
  assert.equal(d.state.overloadSince, null);
  assert.equal(d.state.calmSince, null);
});

test("median helper", () => {
  assert.equal(median([]), 0);
  assert.equal(median([3]), 3);
  assert.equal(median([1, 9, 3]), 3);
});

// ── overload flag ───────────────────────────────────────────────────────────

test("overloadFromState: on after overload hold, off after 10s calm, sticky between", () => {
  let st = govInit(1, 0); // at the pixel floor — the flag is the only lever left
  let d = govStep(st, 200, 20_000);
  assert.equal(overloadFromState(d.state, 20_000, false), false); // just began
  d = govStep(d.state, 200, 20_000 + GOV_OVERLOAD_HOLD_MS);
  assert.equal(overloadFromState(d.state, 20_000 + GOV_OVERLOAD_HOLD_MS, false), true);
  // between bands: sticky (keeps previous)
  d = govStep(d.state, 60, 40_000);
  assert.equal(overloadFromState(d.state, 40_000, true), true);
  // calm begins: still sticky until 10s of calm
  d = govStep(d.state, 10, 50_000);
  assert.equal(overloadFromState(d.state, 55_000, true), true);
  d = govStep(d.state, 10, 60_001);
  assert.equal(overloadFromState(d.state, 60_001, true), false);
});

test("setOverloaded/isOverloaded module store round-trips", () => {
  assert.equal(isOverloaded(), false);
  setOverloaded(true);
  assert.equal(isOverloaded(), true);
  setOverloaded(false);
  assert.equal(isOverloaded(), false);
});

test("lever order: tick-stretch flag engages before any resolution step (round-16 quality contract)", () => {
  const h = hold(govInit(2, 0), 200, T0, GOV_OVERLOAD_HOLD_MS);
  assert.equal(overloadFromState(h.st, h.end, false), true, "smoothness lever on at the hold");
  assert.deepEqual(h.steps, [], "resolution untouched while the stretch grace runs");
  const later = hold(h.st, 200, h.end + 2_000, GOV_STRETCH_GRACE_MS - 4_000);
  assert.deepEqual(later.steps, [], "still untouched just inside the grace");
  assert.equal(govStep(later.st, 200, h.end + GOV_STRETCH_GRACE_MS).apply, 1.75, "pixels sacrificed only after the grace expires");
});

test("the map says what it eased, in plain words, only when it did", () => {
  assert.deepEqual(deviceNoteLines([]), []);
  const lines = deviceNoteLines(["lean", "soft"]);
  assert.deepEqual(lines.slice(0, 2), [DEVICE_NOTES.soft, DEVICE_NOTES.lean]);
  assert.match(lines[2], /all the data stay on/);
  for (const l of Object.values(DEVICE_NOTES)) assert.doesNotMatch(l, /×|—|governor|tier/);
});

test("nothing pops up over the map for it: one mark, pressed to read (owner 2026-12-27)", () => {
  const src = (p: string) => readFileSync(new URL(p, import.meta.url), "utf8");
  const page = src("../pages/datamap.tsx");
  assert.match(page, /<DeviceMark notes=\{deviceNotes\} \/>/);
  assert.doesNotMatch(page, /setDeviceNotice|Render resolution/);
  assert.match(page, /noteDevice\("capped", tier\.tier === "reduced"\)/); // a 3x phone drawn at 2x is not news
  assert.match(src("../components/DeviceMark.tsx"), /useState\(false\)/);
});

// ── fragile-GPU classification (repair 2026-08-05) ──────────────────────────
// Field defect: a "no-webgl" boot probe (Chrome GPU process down — the exact
// fragile state the mitigations exist for) left INTEGRATED_GPU false and
// silently DISABLED the tile-cache mitigation on the crashing Iris Xe
// machine. The affirmative dead-GPU read must classify as fragile; unknown
// must not.
test('isFragileGpu: Intel integrated yes, Arc no, dead-GPU probe yes (fail-safe), unknown no', () => {
  assert.equal(isFragileGpu('Google Inc. (Intel) | ANGLE (Intel, Intel(R) Iris(R) Xe Graphics (0x00009A49) Direct3D11 vs_5_0 ps_5_0, D3D11)'), true, 'the field machine itself');
  assert.equal(isFragileGpu('Intel | Intel(R) UHD Graphics 630'), true);
  assert.equal(isFragileGpu('Intel | Intel(R) Arc(TM) A770 Graphics'), false, 'Arc is discrete');
  assert.equal(isFragileGpu('no-webgl'), true, 'dead GPU process at boot -> mitigations ON, never silently off');
  assert.equal(isFragileGpu('unavailable'), false, 'unknown stays non-fragile');
  assert.equal(isFragileGpu('NVIDIA | NVIDIA GeForce RTX 4070'), false);
  assert.equal(isFragileGpu('Apple | Apple M2'), false, 'Apple integrated is not the fragile class');
});


// ── F-C: the celestial surfaces were never capped (2026-08-14) ─────────────
// datamap.tsx has always clamped its map canvas to tier.pixelRatioCap. The two
// celestial surfaces — celestialSky.ts (a SECOND WebGL2 context) and
// spaceFrame.ts (2D canvases) — sized their backing stores from raw
// devicePixelRatio and did not import this module at all. On a 3x phone that is
// 9x the backing-store pixels of a 1x surface, for every raster op they do.
//
// SCOPE, stated so nobody re-derives an overclaim: this bounds MEMORY and FILL
// RATE. It does NOT speed up the Moon's CPU raycast — patchBufDims() sizes that
// buffer in CSS px against MOON_PATCH_*_LONG_PX, so it never depended on DPR.

function withGlobals<T>(dpr: number, tier: unknown, fn: () => T): T {
  const g = globalThis as Record<string, unknown>;
  const prevDpr = g.devicePixelRatio;
  const prevTier = g.__vtDeviceTier;
  g.devicePixelRatio = dpr;
  if (tier === undefined) delete g.__vtDeviceTier; else g.__vtDeviceTier = tier;
  try { return fn(); } finally {
    g.devicePixelRatio = prevDpr;
    if (prevTier === undefined) delete g.__vtDeviceTier; else g.__vtDeviceTier = prevTier;
  }
}

test("surfacePixelRatio: honours the shared __vtDeviceTier cap when datamap has published one", () => {
  // One machine, one classification: all three surfaces must agree rather than
  // each computing its own reading from different inputs.
  assert.equal(withGlobals(3, { tier: "minimal", pixelRatioCap: 1 }, () => surfacePixelRatio()), 1);
  assert.equal(withGlobals(3, { tier: "reduced", pixelRatioCap: 1.5 }, () => surfacePixelRatio()), 1.5);
  assert.equal(withGlobals(3, { tier: "full", pixelRatioCap: 2 }, () => surfacePixelRatio()), 2);
});

test("surfacePixelRatio: falls back to classifying the caller's own renderer", () => {
  // celestialSky passes its own GL renderer string, so a software rasterizer is
  // caught even if datamap.tsx never ran (celestial-only routes, direct entry).
  assert.equal(
    withGlobals(3, undefined, () => surfacePixelRatio("Google SwiftShader")), 1,
    "software renderer -> minimal tier, cap 1",
  );
  assert.equal(
    withGlobals(3, undefined, () => surfacePixelRatio("NVIDIA GeForce RTX 4070")), 2,
    "full tier still caps at 2 (the 3rd x is invisible and quadratic)",
  );
});

test("surfacePixelRatio: never exceeds the device, never drops below 1", () => {
  // A 1x device must not be UPscaled by a cap of 2 — the cap is a ceiling only.
  assert.equal(withGlobals(1, { tier: "full", pixelRatioCap: 2 }, () => surfacePixelRatio()), 1);
  // Absent/garbage DPR must not produce 0 (a 0-px backing store is a blank canvas).
  assert.equal(withGlobals(0, { tier: "full", pixelRatioCap: 2 }, () => surfacePixelRatio()), 1);
  assert.equal(withGlobals(undefined as unknown as number, undefined, () => surfacePixelRatio()), 1);
});


test("both celestial surfaces size their backing store through the cap, not raw DPR", async () => {
  // The unit tests above prove the helper is correct; this proves it is WIRED.
  // Without it the helper could be perfect and both files still uncapped.
  const fs = await import("node:fs");
  const path = await import("node:path");
  const url = await import("node:url");
  const here = path.dirname(url.fileURLToPath(import.meta.url));

  // Q19 (2026-08-14): extended past the two celestial files to EVERY client
  // module that sizes a canvas. D8 found three more the moment it was written —
  // DataWorldMap (3 sites), bot.tsx, login.tsx — and login's was the largest of
  // all: a full-viewport animated canvas with its own rAF loop, not the small
  // widget its filename suggests. Naming files individually would have missed
  // the next one, so the companion test below closes the whole class.
  for (const rel of ["celestial/celestialSky.ts", "celestial/spaceFrame.ts"]) {
    const raw = fs.readFileSync(path.join(here, rel), "utf8");
    // STRIP COMMENTS FIRST (PROGRAM_STATE.md L15): the comments explaining this
    // very fix quote `devicePixelRatio`, and a source scan cannot tell code
    // from prose about code. Four checks were broken this way before the rule.
    const code = raw.split("\n").filter((l) => !/^\s*(\/\/|\*|\/\*)/.test(l)).join("\n");

    assert.ok(
      /surfacePixelRatio\s*\(/.test(code),
      `${rel} must size its backing store via surfacePixelRatio()`,
    );
    const resize = code.slice(code.indexOf("function resizeBacking"));
    assert.ok(
      !/devicePixelRatio/.test(resize.slice(0, 600)),
      `${rel}'s resizeBacking() must not read devicePixelRatio directly — ` +
      `that is the uncapped path this fix removed`,
    );
  }
});


test("no client module sizes a canvas from raw devicePixelRatio", async () => {
  // D8 as an assertion rather than a counter. `uncapped_surface` reached 0 in
  // Q19; this is what keeps it there — a counter tells you afterwards, a test
  // stops the merge.
  //
  // deviceTier.ts itself is the ONE legitimate reader: it is where the clamp
  // lives. Everything else goes through surfacePixelRatio().
  const fs = await import("node:fs");
  const path = await import("node:path");
  const cp = await import("node:child_process");
  const url = await import("node:url");
  const here = path.dirname(url.fileURLToPath(import.meta.url));
  const root = path.resolve(here, "..", "..", "..");

  const files = cp.execFileSync("git", ["ls-files", "client/src/**/*.ts", "client/src/**/*.tsx"],
    { cwd: root, encoding: "utf8" })
    .split("\n")
    .filter((f) => f && !f.includes(".test.")
      // Two legitimate readers, and only two:
      //  - lib/deviceTier.ts  — where the clamp itself lives.
      //  - pages/datamap.tsx  — where the tier reading is PRODUCED. It needs the
      //    raw ratio as INPUT to classifyDevice (alongside the GL renderer
      //    string) and publishes the result on __vtDeviceTier for every other
      //    surface to consume. It cannot call surfacePixelRatio() without
      //    circularity. The test below proves it still clamps, so this
      //    exemption cannot quietly become a loophole.
      && !f.endsWith("lib/deviceTier.ts") && !f.endsWith("pages/datamap.tsx"));

  const offenders: string[] = [];
  for (const f of files) {
    const raw = fs.readFileSync(path.join(root, f), "utf8");
    // Strip comments FIRST (PROGRAM_STATE.md L15) — the comments explaining
    // this very fix quote `devicePixelRatio`, and a source scan cannot tell
    // code from prose about code.
    const code = raw.split("\n").filter((l) => !/^\s*(\/\/|\*|\/\*)/.test(l)).join("\n");
    if (/\bwindow\.devicePixelRatio|\bglobalThis\.devicePixelRatio/.test(code)) offenders.push(f);
  }

  assert.deepEqual(
    offenders, [],
    `these modules read devicePixelRatio directly instead of surfacePixelRatio():\n` +
    offenders.map((f) => `  ${f}`).join("\n") +
    `\n\nBacking-store cost is QUADRATIC in the ratio — an uncapped 3x phone ` +
    `allocates 9x the pixels of a 1x surface, for every raster op the module does.`,
  );
});


test("datamap.tsx — the one exempt reader — still clamps to the tier cap", async () => {
  // The exemption above is only safe while this stays true. An allowlist entry
  // that stops honouring the rule is worse than no rule at all: it looks
  // covered while it is not.
  const fs = await import("node:fs");
  const path = await import("node:path");
  const url = await import("node:url");
  const here = path.dirname(url.fileURLToPath(import.meta.url));
  const raw = fs.readFileSync(path.resolve(here, "..", "pages", "datamap.tsx"), "utf8");
  const code = raw.split("\n").filter((l) => !/^\s*(\/\/|\*|\/\*)/.test(l)).join("\n");

  assert.match(code, /classifyDevice\s*\(/,
    "datamap.tsx is exempt because it PRODUCES the tier reading — if it no " +
    "longer calls classifyDevice, it is just another uncapped reader");
  assert.match(code, /Math\.min\(\s*dpr\s*,\s*tier\.pixelRatioCap\s*\)/,
    "datamap.tsx must still clamp the raw ratio to tier.pixelRatioCap before " +
    "sizing anything");
  assert.match(code, /__vtDeviceTier/,
    "datamap.tsx must keep publishing __vtDeviceTier — surfacePixelRatio() " +
    "reads it so all surfaces share one classification");
});

test("another monitor: the ratio is worked out anew, from that screen and the tier's cap", async () => {
  const { ratioOn } = await import("./deviceTier.ts");
  assert.deepEqual(ratioOn(1, 2), { ceil: 1, override: null }, "a laptop at 1.5 plugged into a plain monitor: the monitor's own");
  assert.deepEqual(ratioOn(1.5, 2), { ceil: 1.5, override: null });
  assert.deepEqual(ratioOn(3, 2), { ceil: 2, override: 2 });
  assert.deepEqual(ratioOn(0, 2), { ceil: 1, override: null });
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  const at = page.indexOf("Math.abs(nowRatio - screenRatio) > 1e-3"), judged = page.indexOf("if (samples.length < 30) return;");
  assert.ok(at > 0 && at < judged, "looked at before anything is judged");
  assert.match(page.slice(at, judged), /setPixelRatio\?\.\(on\.override\)[\s\S]*gov = govInit\(on\.ceil[\s\S]*samples\.length = 0/);
});
