// Run: npx tsx --test client/src/pages/datamap.satCamera.test.ts
//
// The satellite lock was fixed and broken several times in July 2026 because the page grew a second writer for the
// same camera each time. These pin the page to ONE writer (lib/orbital/craftCameraHost). Whether the craft is drawn
// in the frame is checked in lib/orbital/craftCamera.test.ts, against the installed MapLibre.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const page = readFileSync(join(here, "datamap.tsx"), "utf8");
const nav = readFileSync(join(here, "../components/MapNavCluster.tsx"), "utf8");
const code = (s: string) => s.replace(/^\s*\/\/.*$/gm, "").replace(/\s\/\/ .*$/gm, "");
const between = (s: string, a: string, b: string) => {
  const i = s.indexOf(a), j = s.indexOf(b, i);
  assert.ok(i >= 0 && j > i, `not found: ${a}`);
  return code(s.slice(i, j));
};

test("the satellite follow never writes MapLibre's camera itself", () => {
  const follow = between(page, "const followTick = () => {", 'if (!enabled["orbital_sats"]) {');
  assert.ok(!/jumpTo\(|easeTo\(|flyTo\(|setCenterElevation|setCenterClampedToGround|isZooming/.test(follow), "only the host moves the camera");
  assert.ok(/craftCamRef\.current\?\.frame\(c, frameCore\(\)\.now\(\)\)/.test(follow), "the host gets the craft's position every frame, at the frame's own time");
  assert.ok(!/dragstart/.test(follow), "a drag turns the view; it never ends the lock");
  const focus = between(page, "const focusSat = (", "const face = () => satCardFace(");
  assert.ok(!/jumpTo\(|easeTo\(|flyTo\(/.test(focus) && /lockSat\("craft", true\)/.test(focus), "a click hands the glide to the host too");
});

test("picking the satellite the camera is on already opens its card and leaves the view alone", () => {
  const focus = between(page, "const focusSat = (", "const face = () => satCardFace(");
  assert.ok(/const same = satFollowRef\.current\?\.index === index && !!craftCamRef\.current\?\.cam\.mode;/.test(focus));
  assert.ok(/if \(!same\) satFollowRef\.current = \{/.test(focus) && /if \(!same\) lockSat\("craft", true\);/.test(focus), "neither the lock's mode nor the camera starts over");
});

test("the camera and the model take the same position in the same frame", () => {
  const f = between(page, "const smoothFollowFrame = () => {", "const host = new CraftCameraHost");
  assert.equal(f.match(/craftNow\(\)/g)?.length, 1, "one position per frame");
  assert.ok(f.indexOf("frame(c,") < f.indexOf("setAnchor("), "camera first, then the model at that position");
});

test("every way out gives the camera back", () => {
  assert.ok(/host\.leave\(\);/.test(between(page, "const stopFollow = () => {", "stopSatFocusRef.current = stopFollow")), "closing the card");
  assert.ok(/craftCamRef\.current\?\.drop\(\);/.test(between(page, "const teardown = () => {\n      try { satWorkerRef", "const followTick")), "layer off or page left");
  const enter = between(page, "const enterSpace = useCallback(", "mountSpaceFrame }");
  assert.ok(/craftCamRef\.current\?\.drop\(\)/.test(enter), "leaving for space");
});

test("other gesture watchers stand aside while a satellite is locked", () => {
  const seam = between(page, "const atFloor = () => {", 'el.addEventListener("wheel", onWheel');
  assert.equal(seam.match(/craftCamRef\.current\?\.active/g)?.length, 3, "wheel, key and pinch cannot fall into the space view");
  const pan = between(page, "const onMove = (e: PointerEvent) => {\n      if (!start", "releaseToFreeLook();");
  assert.ok(/if \(craftCamRef\.current\?\.active\) return;/.test(pan), "a long drag does not drop the lock");
});

test("letting go gives the ordinary map back: the whole sky, the selection kept", () => {
  const host = between(page, "const host = new CraftCameraHost", "craftCamRef.current = host;");
  assert.ok(/onMode: \(mode\) => \{[\s\S]*lockMode = lock;[\s\S]*satRepushRef\.current\?\.\(\);/.test(host), "the other satellites come back the moment the lock is off");
  assert.ok(/onTapOff: [^\n]*setDetailMin\(true\)/.test(host) && !/onTapOff: [^\n]*(setDetail\(null|stopFollow)/.test(host), "a tap off it folds the card, it does not clear the selection");
  assert.equal(code(page).match(/applyFollowSolo\(\w+, soloIndex\(\)\)/g)?.length, 2, "alone on screen only while locked");
  // from below, the way back starts with the camera near the ground, where satellites are switched off: that used to end the follow
  assert.ok(/const op = craftCamRef\.current\?\.active \? 1 : lodOpacity/.test(page));
});

test("a satellite picked in the search from near the ground gets a position before the lock", () => {
  const wait = between(page, "satWhenLiveRef.current = (then) => {", "const applyLod = () => {");
  assert.ok(/if \(!lodPaused \|\| !worker\) \{ then\(\); return; \}/.test(wait) && /type: "tick", timeMs: simNow\(\)/.test(wait), "positions stand still down there: ask for one now");
  const tick = between(page, "worker.onmessage = (ev: MessageEvent<SatWorkerOutbound>) => {", 'worker.postMessage({ type: "init", gp })');
  assert.ok(tick.indexOf("setTickTime(") < tick.indexOf("waiting?.()"), "the lock starts from the new position");
  assert.ok(/focusSatByIndexRef\.current = \(index\) => \{/.test(page) && /whenLive\(go\)/.test(page), "the search goes through it");
});

test("while the lock has the camera only a tap right on something in space answers, and a piece it opens replaces the satellite", () => {
  const hook = code(readFileSync(join(here, "../hooks/useSpaceJunk.ts"), "utf8"));
  assert.ok(/satCameraHeld: \(\) => craftCamRef\.current\?\.active \?\? false/.test(page), "held = the lock, or the glide back out of it");
  assert.ok(/if \(craftCamRef\.current\?\.cam\.mode\) return \{ front: 3, not: /.test(page), "what lies behind on the ground stays closed (owner, 2026-12-28), and so does the locked one itself");
  assert.ok(/if \(!args\.current\.satCameraHeld\(\)\) centre\(\);/.test(hook), "the piece comes to the middle once the lock has handed the map back");
  assert.ok(/openCard: \(card\) => \{ stopSatFocusRef\.current\?\.\(\); setDetail\(card\); \}/.test(page));
});

test("the lock and the new page share the middle of the view", () => {
  const lock = between(page, "const lockSat = useCallback(", "}, []);");
  assert.ok(/centredRef\.current\) setCentred\(null\)/.test(lock), "what an earlier click centered lets go");
  assert.ok(/if \(!go && craftCamRef\.current\?\.active\) return;/.test(page), "a card opening never moves the map under the lock");
  assert.ok(/if \(mode\) viewPadRef\.current = NO_PAD;/.test(page), "after the lock the page starts from no padding");
});

test("every camera button, key and the dial drive the locked satellite, and the rig writes nothing", () => {
  const frame = between(nav, "const frame = (now: number) => {", "const lc = map.getCenter()");
  assert.ok(/if \(craft\(\)\) \{[\s\S]*return;\s*\}/.test(frame), "the rig's frame ends before its jumpTo");
  for (const verb of ["rotateBy", "tiltBy", "panBy", "zoomBy", "faceBearing", "reset"]) assert.ok(new RegExp(`c\\.${verb}\\(`).test(nav), verb);
  assert.ok(/craftCamera=\{\(\) => \{ if \(spaceActiveRef\.current\) return spaceHandleRef\.current\?\.buttons \?\? null; const h = craftCamRef\.current; return h\?\.active \? h\.cam : null; \}\}/.test(page));
  // no hold verb reaches past the shared helpers to the rig
  assert.ok(!/hold(Rot|Tilt) = \(sign: 1 \| -1\): HoldFn => \(dt\) => \{ rig\(\)/.test(nav));
});

test("nothing takes the camera to the ground spot, whatever switches are on (owner 2026-12-28)", () => {
  const tools = between(page, "<div ref={satToolsRef}", "the separate ephemeris inspect overlay");
  assert.ok(!/ground lock/i.test(tools) && !/lockSat\("ground/.test(page), "the ground lock is gone");
  const spot = tools.slice(tools.indexOf("aria-pressed={showNadir}"));
  assert.ok(/onClick=\{\(\) => setShowNadir\(!showNadir\)\}/.test(spot), "the ground spot switch only shows the mark");
  assert.ok(/groundMark\.show\(showNadirRef\.current && !onBoard \? c : null\);/.test(page), "and the mark rides the craft's own position");
  assert.ok(!/easeTo|flyTo|jumpTo/.test(code(readFileSync(join(here, "../lib/orbital/groundMark.ts"), "utf8"))), "the mark never moves the map");
});

test("the satellite tools say which satellite they are for, and are big enough to press", () => {
  const tools = between(page, "<div ref={satToolsRef}", "the separate ephemeris inspect overlay");
  assert.ok(/vt-sat-tools-name[\s\S]*satFollowRef\.current\?\.name/.test(tools), "its name is on them, also when another card is open");
  assert.ok(!/vt-satfinder-chip/.test(tools) && !/[\u25C9\u2316\u25CE]/.test(tools), "no tiny chips, no symbol characters for icons");
  const css = readFileSync(join(here, "../index.css"), "utf8"), rule = /\.vt-sat-tool \{[^}]*\}/.exec(css)?.[0] ?? "";
  assert.ok(Number(/height: (\d+)px/.exec(rule)?.[1]) >= 36 && Number(/font-size: (\d+)px/.exec(rule)?.[1]) >= 14, rule);
});
