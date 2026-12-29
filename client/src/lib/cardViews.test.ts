import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { glides } from "./vesselLayer.ts";
import { lonLatToMercator } from "./orbital/satBuffer.ts";

const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf-8");
const css = readFileSync(new URL("../index.css", import.meta.url), "utf-8");
const at = (lon: number, lat: number) => { const p = lonLatToMercator(lon, lat); return { mercX: p.x, mercY: p.y }; };

// the owner, 2026-12-29: "it has inspect highlighted and when you switch to the other modes like orbit, and onboard it
// doesn't change the highlight should it in the ui"
test("RATCHET: the lit button is the view you are in, on a satellite's card and a ship's", () => {
  assert.doesNotMatch(page, /label: "Inspect", primary/, "Inspect is not lit for good");
  for (const v of ["inspect", "orbit", "board"]) assert.match(page, new RegExp(`view: "${v}", run: \\(\\) => lockSat\\("${v}"\\)`));
  assert.match(page, /a\.view === \(detail\.kind === "satellite" \? satView : inspecting \? "inspect" : null\)/);
  assert.match(page, /setSatView\(mode === "craft" \? satKindRef\.current : mode\);/, "let go, none is lit");
});

test("RATCHET: a press moves none of the other buttons: no button changes its words' width", () => {
  assert.doesNotMatch(page, /\? "Stand back"/);
  assert.match(page, /<span data-wide=\{WATCH_LABEL\.on\}>\{row\.watch\.label\}<\/span>/);
  assert.match(page, /<span data-wide=\{FOLLOW_LABEL\.on\}>\{row\.follow\.label\}<\/span>/);
  assert.match(css, /\.vt-card-toggle > span\[data-wide\]::after \{ content: attr\(data-wide\)/);
});

// "on the plane inspect button it jumps"
test("RATCHET: while the rig rides a plane the page does not slide the camera away from it", () => {
  const fit = page.slice(page.indexOf("const fit = () => {"), page.indexOf("map.easeTo({ padding: pad, duration: 260"));
  assert.match(fit, /if \(\(flightFollowRef\.current \|\| centredRef\.current\?\.plane\) && planeTargetRef\.current\(\)\) return;/);
  assert.match(page, /viewPad=\{\(\) => viewPadRef\.current\}/, "the rig takes the middle over itself");
});

test("the open ship glides to its next report; a leap is taken at once", () => {
  assert.equal(glides(at(10.6, 59.68), at(10.602, 59.681)), true);
  assert.equal(glides(at(10.6, 59.68), at(10.8, 59.68)), false);
});
