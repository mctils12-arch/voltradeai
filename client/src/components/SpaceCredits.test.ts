// The small credit line of the space view (SpaceCredits.tsx): what stays on screen and what its popup needs.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { SpaceCredits } from "./SpaceCredits";
import registry from "../../../datacore/attributions.json";

const line = (short: string | undefined, trueScale: boolean): string => renderToStaticMarkup(createElement(SpaceCredits, {
  caption: { credits: [{ text: "Moon close up: Kaguya Terrain Camera, ©JAXA/SELENE", short }, { text: "Milky Way: somebody" }], trueScale, squeezePct: 60, sizeTimes: 8, sunCap: 4 },
}));

test("one short line: the owner's notice and the scale, not the long credits", () => {
  const h = line("©JAXA/SELENE", false);
  assert.match(h, /©JAXA\/SELENE/);
  assert.match(h, /Not to scale/);
  assert.doesNotMatch(h, /Milky Way|Terrain Camera|squeezed/, "that is the popup's");
  assert.match(h, /<button[^>]*aria-expanded="false"/);
  assert.match(h, /aria-label="Credits and scale of this view"/);
});
test("a squeezed view never passes for the true one, and the true one is not called wrong", () => {
  assert.match(line(undefined, false), /Not to scale/);
  assert.doesNotMatch(line(undefined, true), /Not to scale/);
});
test("the popup opens by mouse, keyboard and finger, and Escape closes it before anything else", () => {
  const src = readFileSync(new URL("./SpaceCredits.tsx", import.meta.url), "utf-8");
  assert.match(src, /onPointerEnter=\{\(e\) => \{ if \(e\.pointerType === "mouse"\) setOpen\(true\)/);
  assert.match(src, /onFocus=/); assert.match(src, /onClick=/);
  assert.match(src, /e\.key === "Escape" && open\) \{ e\.preventDefault\(\); e\.stopPropagation\(\)/);
  assert.match(src, /href=\{CREDITS_PATH\}/, "the page with the licenses, as CC BY 4.0 lets us");
});
test("no credit is written on the canvas any more", () => {
  const frame = readFileSync(new URL("../lib/celestial/spaceFrame.ts", import.meta.url), "utf-8");
  assert.doesNotMatch(frame, /capLines/);
  assert.match(frame, /credits\.push\(\{ text: MILKY_WAY_CREDIT \}\)/);
});
test("the credits page names Kaguya's owners and how its pictures may be used", () => {
  const trek = (registry as { sources: { id: string; credit: string; on_screen: string; on_screen_text: string }[] }).sources.find((s) => s.id === "jaxa-kaguya")!;
  assert.match(trek.credit, /JAXA\/SELENE/);
  assert.equal(trek.on_screen_text, "©JAXA/SELENE");
});
