// Run: npx tsx --test client/src/lib/mapFullscreen.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { askFullscreen, FULLSCREEN_CLASS, hasRealFullscreen, isPageFullscreen, type FullscreenDoc } from "./mapFullscreen.ts";
import { BANNER_CLOSED, bannerFor, type BannerState } from "./topBanner.ts";

const read = (rel: string) => fs.readFileSync(new URL(rel, import.meta.url), "utf8");

function browser(opts: { refuse?: boolean } = {}): FullscreenDoc & { calls: string[] } {
  const calls: string[] = [];
  const d: FullscreenDoc & { calls: string[] } = {
    calls, fullscreenEnabled: true, fullscreenElement: null,
    documentElement: { requestFullscreen: async () => { calls.push("in"); if (opts.refuse) throw new Error("denied"); d.fullscreenElement = d.documentElement; } },
    exitFullscreen: async () => { calls.push("out"); d.fullscreenElement = null; },
  };
  return d;
}

test("the browser's own fullscreen is used where there is one, and its state is the browser's", async () => {
  const d = browser();
  assert.equal(hasRealFullscreen(d), true);
  assert.equal(await askFullscreen(d, true), "browser");
  assert.equal(isPageFullscreen(d), true);
  assert.equal(await askFullscreen(d, false), "browser");
  assert.equal(isPageFullscreen(d), false);
  assert.deepEqual(d.calls, ["in", "out"]);
});

test("the request goes out inside the press, before anything is awaited", () => {
  const d = browser();
  void askFullscreen(d, true);
  assert.deepEqual(d.calls, ["in"]);
});

test("a browser without it (iPhone), or one that refuses: the page puts its bars away, and can bring them back", async (t) => {
  const none: FullscreenDoc = { documentElement: {} };
  assert.deepEqual(await askFullscreen(none, true), { page: true });
  assert.deepEqual(await askFullscreen(none, false), { page: false });
  t.mock.method(console, "warn", () => {});
  const no = browser({ refuse: true });
  assert.deepEqual(await askFullscreen(no, true), { page: true });
  assert.deepEqual(await askFullscreen(no, false), { page: false }, "nothing of the browser's to leave");
});

test("a video's own fullscreen is not the map's", () => {
  const d = browser();
  d.fullscreenElement = {};
  assert.equal(isPageFullscreen(d), false);
});

test("the site's bars are hidden in fullscreen, so the top banner never opens there: it left a blank strip", () => {
  const open: BannerState = { open: true, closeAt: null };
  assert.deepEqual(bannerFor(open, true), BANNER_CLOSED);
  assert.equal(bannerFor(open, false), open);
  assert.match(read("./topBanner.ts"), /state = bannerFor\(bannerNext\(state, e, Date\.now\(\)\), barsHidden\(\)\)/);
  const css = read("../mapTidy.css");
  assert.ok(css.includes(`body.${FULLSCREEN_CLASS} .vt-map-search-menu { display: none; }`), "nor does the search field's menu button, which would do nothing");
  assert.match(read("../main.tsx"), /import "\.\/mapClear\.css";\s*import "\.\/mapTidy\.css";/);
  assert.match(read("../pages/datamap.tsx"), /const \[fullscreen, setFullscreen\] = useMapFullscreen\(\);/);
});
