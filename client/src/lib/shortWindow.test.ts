// The owner's browser window is 1280 x 551 inside. It is a PC. `npx tsx --test client/src/lib/shortWindow.test.ts`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { isHandheld, isPhoneViewport } from "./phoneViewport.ts";
import { detailFor } from "./google3d.ts";

const src = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const win = (innerWidth: number, coarse: boolean) => ({ innerWidth, matchMedia: (q: string) => ({ matches: coarse && q === "(pointer: coarse)" }) });

test("a short window on a PC is not a phone; a phone is one held either way", () => {
  assert.equal(isHandheld(win(1280, false)), false, "the owner's PC, 1280 x 551");
  assert.equal(isPhoneViewport(win(1280, false)), false);
  assert.equal(isHandheld(win(390, true)), true);
  assert.equal(isHandheld(win(780, true)), true, "the S24 on its side");
  assert.equal(isHandheld(win(1024, true)), true, "a tablet");
  assert.equal(isHandheld(undefined), false);
});

test("Google 3D is drawn on it as on a PC: finer, and twice as much kept", () => {
  assert.deepEqual(detailFor(isHandheld(win(1280, false)), 1280, 495), { errorTarget: 8, pixelRatio: 2, maxMB: 1024 });
  assert.match(readFileSync(path.join(src, "components/Google3dView.tsx"), "utf8"), /const small = renderer\.capabilities\.maxTextureSize < 8192 \|\| isHandheld\(\);/);
});

test("nothing calls a window a phone because it is short", () => {
  const files = (readdirSync(src, { recursive: true }) as string[]).filter((f) => /\.tsx?$/.test(f) && !/\.test\./.test(f));
  assert.ok(files.length > 200);
  const byHeight = /Math\.min\([^()]*(?:[wW]idth|\bw\b)[^()]*,[^()]*(?:[hH]eight|\bh\b)[^()]*\)\s*<=?\s*\d{3}|(?:innerHeight|clientHeight|viewport\.height|\bvh)\s*<=?\s*\d{3}/;
  const found = files.filter((f) => byHeight.test(readFileSync(path.join(src, f), "utf8")));
  // the 3D city's own line is being changed in its own pull request
  assert.deepEqual(found.filter((f) => !f.endsWith("cityLayer.ts")), []);
});

test("the stylesheets shorten what must fit, and nothing else asks for a short window without a finger on it", () => {
  const found: string[] = [];
  for (const f of (readdirSync(src, { recursive: true }) as string[]).filter((x) => x.endsWith(".css"))) {
    for (const [, q] of readFileSync(path.join(src, f), "utf8").replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/@media ([^{]*max-height[^{]*)\{/g)) {
      for (const part of q.split(/,(?![^(]*\))/)) if (/max-height/.test(part) && !/coarse|hover: none/.test(part)) found.push(part.trim());
    }
  }
  // the button column (twice) and the plane's timeline beside its card
  assert.deepEqual(found.sort(), ["(max-height: 574px)", "(max-height: 655px)", "(min-width: 1100px) and (max-height: 800px)"]);
});
