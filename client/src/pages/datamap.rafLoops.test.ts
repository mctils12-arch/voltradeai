// ONE LOOP PER VIEW (Rendering & Motion Law, CLAUDE.md: client/src/render/
// frameCore.ts is THE requestAnimationFrame loop). 2026-12-16: datamap.tsx's
// private loops — the GL-loss frame recorder, the debug FpsChip and the
// satellite smooth follow — now register on frameCore. This file is the
// ratchet: the page's count of `requestAnimationFrame(` may only go down, and
// the three migrated callers must stay on frameCore.
//
// What still calls requestAnimationFrame in datamap.tsx, and why (8 sites):
//   * the ADS-B governor sampler (2 sites: arm + re-arm) — drives load
//     shedding; stays until a migration is proven behaviour-identical (see
//     the comment above it in datamap.tsx).
//   * the space-view time-warp loop `warpLoop` (2 sites) — runs only while
//     the sim clock is warped; belongs with the space-view frame work
//     (spaceFrame.ts), which is a larger, separate change.
//   * four ONE-SHOT next-frame deferrals, not loops: registerIcons after a
//     style swap, the legend scrollIntoView, the hover-pick coalescer, and
//     the terrain-exaggeration slider coalescer.
// Lower PAGE_RAF_SITES when one of these moves; never raise it.
// Run: npx tsx --test client/src/pages/datamap.rafLoops.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const pageSrc = fs.readFileSync(path.join(here, "datamap.tsx"), "utf8");

/** Pin: 14 on origin/main before this change, 8 after it. */
const PAGE_RAF_SITES = 8;

const count = (src: string, re: RegExp) => (src.match(re) ?? []).length;

/** `len` characters of source starting at a declaration */
function slice(src: string, start: RegExp, len = 2400): string {
  const m = start.exec(src);
  assert.ok(m, `missing ${start}`);
  return src.slice(m.index, m.index + len);
}

test("datamap.tsx's requestAnimationFrame( call sites cannot grow", () => {
  const n = count(pageSrc, /requestAnimationFrame\(/g);
  assert.ok(n <= PAGE_RAF_SITES, `datamap.tsx has ${n} requestAnimationFrame( sites, pin is ${PAGE_RAF_SITES}: register on frameCore() instead (Rendering & Motion Law)`);
});

test("the GL-loss frame recorder runs on frameCore and keeps long gaps", () => {
  const s = slice(pageSrc, /function startFrameRecorder\(\)/, 600);
  assert.ok(/frameCore\(\)\.register\(/.test(s), "startFrameRecorder must register on frameCore");
  assert.ok(!/requestAnimationFrame/.test(s), "startFrameRecorder must not run its own rAF");
  // the frame's own timestamp: frameCore's dt is clamped to 100 ms, a TDR stall is seconds
  assert.ok(/register\(\(_dt, t\)/.test(s), "the recorder must read the frame timestamp, not the clamped dt");
  const stop = slice(pageSrc, /function stopFrameRecorder\(\)/, 200);
  assert.ok(/offFrameRecorder\?\.\(\)/.test(stop), "stopFrameRecorder must unregister (Law IV)");
});

test("the debug FpsChip counts frameCore frames and unregisters on unmount", () => {
  const s = slice(pageSrc, /function FpsChip\(\)/, 700);
  assert.ok(/return frameCore\(\)\.register\(/.test(s), "FpsChip's effect must return frameCore's unregister");
  assert.ok(!/requestAnimationFrame/.test(s), "FpsChip must not run its own rAF");
});

test("the satellite smooth follow is a frameCore SIM callback, idle with nothing followed", () => {
  const s = slice(pageSrc, /const smoothFollowFrame = \(\) => \{/, 400);
  assert.ok(!/requestAnimationFrame/.test(s), "smoothFollowFrame must not re-arm a rAF of its own");
  assert.ok(/^\s*const smoothFollowFrame = \(\) => \{\s*const f = satFollowRef\.current;\s*if \(!f \|\| document\.hidden\) return;/m.test(s),
    "with nothing followed the callback must return before any work");
  assert.ok(/frameCore\(\)\.register\(smoothFollowFrame, PRIORITY\.SIM/.test(pageSrc), "smoothFollowFrame must register on frameCore at PRIORITY.SIM");
  // both teardown paths (sats-off early return and the effect cleanup) unregister
  assert.ok(count(pageSrc, /stopSmoothFollow\(\);/g) >= 2, "both orbital teardown paths must unregister the follow");
  assert.ok(!/smoothRaf/.test(pageSrc), "no private smooth-follow rAF handle may remain");
});
