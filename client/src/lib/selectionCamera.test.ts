// selectionCamera.test.ts — FOLLOW ↔ FREE LOOK and the edge arrow (owner 2026-12-15: "you can still rotate,
// pan and tilt around the plane" and "you can be in China, but it's still there"). The rendered behaviour —
// small pan / zoom / rotate keep FOLLOW, a long drag frees it, the arrow appears and a tap resumes — is driven
// end to end by the harness battery `--page detailcard`; this pins the geometry and the page's wiring.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { isDeliberatePan, edgeArrow, greatCircleKm, FREE_LOOK_DRAG_FRACTION, ARROW_INSET_PX } from "./selectionCamera";

const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf-8");

test("a pan is deliberate past a third of the short side — small pans keep FOLLOW", () => {
  assert.equal(FREE_LOOK_DRAG_FRACTION, 1 / 3);
  assert.equal(isDeliberatePan(50, 0, 412, 915), false);
  assert.equal(isDeliberatePan(130, 0, 412, 915), false, "130 < 412/3");
  assert.equal(isDeliberatePan(140, 0, 412, 915), true);
  assert.equal(isDeliberatePan(100, 100, 412, 915), true, "diagonal counts by length");
  assert.equal(isDeliberatePan(500, 0, 0, 0), false, "no size, no decision");
});

test("no arrow while the target is on screen", () => {
  assert.equal(edgeArrow({ x: 200, y: 400 }, 412, 800), null);
  assert.equal(edgeArrow(null, 412, 800), null);
  assert.equal(edgeArrow({ x: NaN, y: 3 }, 412, 800), null);
});

test("off screen: the arrow sits on the inset edge toward the target and points at it", () => {
  const right = edgeArrow({ x: 5000, y: 400 }, 1000, 800)!;
  assert.ok(Math.abs(right.x - (1000 - ARROW_INSET_PX)) < 1e-6, `x ${right.x}`);
  assert.ok(Math.abs(right.y - 400) < 2);
  assert.ok(Math.abs(right.angleDeg - 90) < 1, `angle ${right.angleDeg}`);
  const up = edgeArrow({ x: 500, y: -900 }, 1000, 800)!;
  assert.ok(Math.abs(up.y - ARROW_INSET_PX) < 1e-6);
  assert.ok(up.angleDeg < 1 || up.angleDeg > 359);
  const leftDown = edgeArrow({ x: -3000, y: 3000 }, 1000, 800)!;
  assert.ok(leftDown.angleDeg > 180 && leftDown.angleDeg < 270, `angle ${leftDown.angleDeg}`);
  for (const a of [right, up, leftDown]) {
    assert.ok(a.x >= ARROW_INSET_PX - 1e-6 && a.x <= 1000 - ARROW_INSET_PX + 1e-6);
    assert.ok(a.y >= ARROW_INSET_PX - 1e-6 && a.y <= 800 - ARROW_INSET_PX + 1e-6);
  }
});

test("per-side insets keep the arrow off the map's chrome", () => {
  const ins = { left: 84, top: 76, right: 180, bottom: 130 };
  const a = edgeArrow({ x: 5000, y: 10 }, 1440, 844, false, ins)!;
  assert.ok(a.x <= 1440 - 180 + 1e-6 && a.y >= 76 - 1e-6);
  assert.equal(edgeArrow({ x: 1300, y: 400 }, 1440, 844, false, ins) !== null, true, "inside the window but under the nav cluster = off the usable map");
});

test("behind the globe counts as off screen even when the projection lands inside", () => {
  const a = edgeArrow({ x: 600, y: 420 }, 1000, 800, true);
  assert.ok(a, "an arrow");
  assert.ok(a!.x === ARROW_INSET_PX || a!.x === 1000 - ARROW_INSET_PX || a!.y === ARROW_INSET_PX || a!.y === 800 - ARROW_INSET_PX);
});

test("distance is great-circle km", () => {
  assert.ok(Math.abs(greatCircleKm(0, 0, 0, 1) - 111.195) < 0.05);
  const phxBeijing = greatCircleKm(-112.07, 33.45, 116.4, 39.9);
  assert.ok(phxBeijing > 10_400 && phxBeijing < 10_900, `${phxBeijing}`);
});

test("the page: a long drag frees, the arrow resumes, both via the frame loop / pointer events", () => {
  assert.match(page, /isDeliberatePan\(e\.clientX - start\.x, e\.clientY - start\.y, box\.clientWidth, box\.clientHeight\)/);
  assert.match(page, /window\.addEventListener\("pointermove", onMove/);
  assert.match(page, /frameCore\(\)\.register\(\(_dt, nowMs\) => \{\s*const el = selArrowRef\.current;/);
  assert.match(page, /onClick=\{resumeFollow\}/);
  const rel = page.slice(page.indexOf("const releaseToFreeLook = () => {"), page.indexOf("// back to FOLLOW"));
  assert.doesNotMatch(rel, /setDetail\(null\)|clearTrail/, "free look never drops the selection");
});

test("the arrow slides along its edge off the map's chrome, or hides when there is no free spot", async () => {
  const { avoidRects } = await import("./selectionCamera");
  const bounds = { left: 84, top: 76, right: 1260, bottom: 770 };
  const legend = { left: 18, top: 420, right: 290, bottom: 836 };
  // on the left edge, over the Legend: moves up above it
  const a = avoidRects({ x: 84 + 80, y: 600 }, 160, 44, [legend], bounds)!;
  assert.ok(a.y + 22 <= legend.top, `moved above the legend (y ${a.y})`);
  assert.equal(a.x, 84 + 80);
  // on the bottom edge under a bar: moves sideways
  const bar = { left: 500, top: 740, right: 900, bottom: 800 };
  const b = avoidRects({ x: 700, y: 770 - 22 }, 160, 44, [bar], bounds)!;
  assert.ok(b.x + 80 <= bar.left || b.x - 80 >= bar.right, `moved beside the bar (x ${b.x})`);
  // nothing in the way: unchanged
  assert.deepEqual(avoidRects({ x: 700, y: 300 }, 160, 44, [legend], bounds), { x: 700, y: 300 });
  // the whole left edge covered: no spot
  assert.equal(avoidRects({ x: 164, y: 400 }, 160, 44, [{ left: 0, top: 0, right: 400, bottom: 900 }], bounds), null);
});
