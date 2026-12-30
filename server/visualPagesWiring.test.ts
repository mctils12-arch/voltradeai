// visualPagesWiring — [PRODUCT 2026-09-10] ratchet: a /data full-overlay
// view can never ship permanently unverified by the visual harness.
//
// The defect class: datamap.tsx wires each full overlay view
// (`const [xOpen, setXOpen] = useState(() => window.location.hash ===
// "#/data/y")`, per that file's own "Full X view — same overlay pattern"
// convention) independently of scripts/visual_check.mjs's PAGES map, which
// enumerates the routes the 390/768/1440 harness actually renders
// (PROMOTION RULE 6). Nothing tied the two together, so a page can ship,
// pass every other gate, and simply never be screenshotted or checked —
// found live this session: 8 routes (filings, earnings, short-volume, cot,
// graph, ats-summary, midas, dtcc-swaps) had sat unwired since as early as
// the first /data build, dtcc-swaps for three weeks. This test makes that
// unrepresentable, the same way layersWiring.test.ts's RATCHET does for
// LAYER_GROUP: every hash-route useState initializer in datamap.tsx must
// have a matching route (any key name) in visual_check.mjs's PAGES map.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));

test("RATCHET: every datamap.tsx hash-route full overlay view is registered in visual_check.mjs PAGES (no permanent visual-harness blind spot)", () => {
  const datamapSrc = fs.readFileSync(
    path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  const hashRoutes = new Set(
    Array.from(datamapSrc.matchAll(/useState\(\(\) => window\.location\.hash === "(#\/[a-zA-Z0-9/_-]+)"\)/g))
      .map((m) => m[1]));
  assert.ok(hashRoutes.size >= 40, `datamap.tsx hash-route scrape looks broken (found ${hashRoutes.size} routes) — if the useState pattern changed, update this scrape AND the visual harness convention together`);

  const visualSrc = fs.readFileSync(path.join(here, "..", "scripts", "visual_check.mjs"), "utf8");
  const pagesMatch = visualSrc.match(/const PAGES = \{([\s\S]*?)\n\};/);
  assert.ok(pagesMatch, "PAGES map not found in scripts/visual_check.mjs — if it was renamed, update this scrape together with it");
  const pagesRouteStrings = Array.from(pagesMatch![1].matchAll(/route:\s*"([^"]+)"/g)).map((m) => m[1]);
  const registeredHashRoutes = new Set(
    pagesRouteStrings.filter((r) => r.includes("#")).map((r) => "#" + r.split("#", 2)[1]));
  assert.ok(registeredHashRoutes.size >= 30, `PAGES scrape looks broken (found ${registeredHashRoutes.size} hash routes)`);

  const unverified = Array.from(hashRoutes).filter((r) => !registeredHashRoutes.has(r)).sort();
  assert.deepEqual(unverified, [],
    `these datamap.tsx full overlay views have no scripts/visual_check.mjs PAGES entry, so the visual harness NEVER renders or checks them at any width: ${unverified.join(", ")} — ` +
    "add a PAGES entry (and a FIXTURES entry for its /api/data/* route if it needs realistic data to render) in the same PR that adds the hash-route useState");
});

// 2026-11-16 [REPAIR]: the time-scrubber battery clicked the close-approach
// toggle a fixed 600 ms after the panel opened. The toggle renders only after
// the aircraft window fetch lands, so on a loaded machine (two harness runs
// side by side) the click missed and four checks failed that pass on an idle
// one. The harness now waits for the control itself, bounded; the missing-
// toggle failure stays.
test("the harness waits for the close-approach toggle itself before clicking it, and still fails when it never appears", () => {
  const src = fs.readFileSync(path.join(here, "..", "scripts", "visual_check.mjs"), "utf8");
  const click = src.indexOf('await page.$eval("[data-vt-timescrub-ca-toggle]", (el) => el.click())');
  assert.ok(click > 0, "the toggle click is still in the time-scrubber battery");
  const opened = src.lastIndexOf('page.waitForSelector("[data-vt-timescrub-panel]"', click);
  assert.ok(opened > 0 && opened < click);
  const between = src.slice(opened, click);
  assert.match(between, /await page\.waitForSelector\("\[data-vt-timescrub-ca-toggle\]", \{ state: "attached", timeout: \d{4,} \}\)\.catch\(\(\) => null\);/,
    "a bounded wait on the control, not only a fixed sleep");
  assert.match(src.slice(click, click + 400), /checks\.failures\.push\("timescrub: close-approach toggle missing for an aircraft window"\)/,
    "a toggle that never appears is still a hard failure");
});

// 2026-12-16 [REPAIR] (hd-1): since the layers panel's "On now" section (v1.0.1708) a layer that is on can sit
// behind "+N more — show all", out of the page. The switch driver read such a row with Playwright's 30 s default,
// three attempts of nine reads each: about 14 minutes per layer, and the whole data page never finished. Every
// read of a row is bounded. Since 2026-12-29 the panel hides no row at all, and a layer that is on stays in its group (owner: "just show all, all the time").
test("no panel row hides behind a control, and the harness's switch driver never reads a row with the 30 s default", () => {
  const src = fs.readFileSync(path.join(here, "..", "scripts", "visual_check.mjs"), "utf8");
  const start = src.indexOf("const clickSwitchVerified = async (id, wantChecked) => {");
  assert.ok(start > 0, "clickSwitchVerified is still the driver's verified toggle");
  const end = src.indexOf("return false;\n      };", start);
  assert.ok(end > start);
  const body = src.slice(start, end);
  const reads = body.match(/sw\.getAttribute\([^)]*\)/g) || [];
  assert.ok(reads.length >= 2, "the driver still reads the switch before and after the press");
  for (const r of reads) assert.match(r, /\{ timeout: SWITCH_READ_MS \}/, `a bounded read: ${r}`);
  const bound = Number((src.match(/const SWITCH_READ_MS = (\d+);/) || [])[1]);
  assert.ok(bound >= 500 && bound <= 3000, `SWITCH_READ_MS is ${bound}: long enough for a loaded machine, far under 30 s`);
  // the control the driver used to press is gone: every row the driver looks for is in the page
  const page = fs.readFileSync(path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  assert.ok(!page.includes("vt-layer-showmore") && !/more — show all/.test(page));
  assert.match(src, /if \(r\.moreButtons\) scaleFailures\.push\(/, "the synthetic registries check it in a real browser");
});

// 2026-12-16 [REPAIR] (hd-2): one `await route.fetch()` in a route handler threw ECONNRESET, uncaught, and the
// run's results (printed at the end) were lost. A handler's own read of the local server is always inside a try.
test("no harness route handler awaits route.fetch() outside a try", () => {
  const lines = fs.readFileSync(path.join(here, "..", "scripts", "visual_check.mjs"), "utf8").split("\n");
  const bare = lines.map((l, i) => [i + 1, l] as const).filter(([, l]) => /route\.fetch\(/.test(l) && !/^\s*\/\//.test(l) && !/try \{/.test(l));
  assert.deepEqual(bare.map(([n, l]) => `${n}: ${l.trim().slice(0, 80)}`), [], "wrap the read: a reset connection must cost one battery line, not the run");
});

// [RULE-REVIEW] 2026-12-16 (zc-1): the "all layers off costs nothing" check
// was red on main for six days on two calls that are base imagery (the pole
// caps our server bakes), which left it unable to notice a new layer call.
// This pins what the check allows, so the list cannot grow quietly: the
// registry, sign-in state and health; and, counted apart and bounded at one
// ask each, the two polar base-imagery paths. Anything else is a failure.
test("the zero-cost check allows exactly the registry, auth, health, and one ask per pole of base imagery", () => {
  const src = fs.readFileSync(path.join(here, "..", "scripts", "visual_check.mjs"), "utf8");
  const start = src.indexOf("v2.4 ZERO-COST-WHEN-OFF + interactive budget");
  assert.ok(start > 0, "the zero-cost check is still in the harness");
  const body = src.slice(start, src.indexOf('label: "zero-cost"', start));
  const set = (name: string) => {
    const m = new RegExp(`const ${name} = new Set\\(\\[([^\\]]*)\\]\\)`).exec(body);
    assert.ok(m, `${name} is declared in the check`);
    return m![1].split(",").map((x) => x.trim().replace(/^"|"$/g, "")).filter(Boolean).sort();
  };
  assert.deepEqual(set("ALLOWED"), ["/api/auth/me", "/api/data/layers", "/api/health"]);
  assert.deepEqual(set("BASE_IMAGERY"), ["/api/data/polar/north", "/api/data/polar/south"]);
  // every other /api path is a failure, and a pole asked twice is one too
  assert.match(body, /if \(BASE_IMAGERY\.has\(u\.pathname\)\) baseImageryCalls\.push\(u\.pathname\);\s*else if \(!ALLOWED\.has\(u\.pathname\)\) disallowed\.push\(u\.pathname\);/);
  assert.match(body, /if \(n > 1\) failures\.push\(`ZERO-COST-WHEN-OFF violated: base imagery/);
  assert.match(body, /if \(disallowed\.length\) failures\.push\(`ZERO-COST-WHEN-OFF violated: layer-data calls/);
  // the base imagery really is on under the all-off switch (the premise of the allowance)
  const datamap = fs.readFileSync(path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  assert.match(datamap, /Under ALL_OFF only the imagery mounts/);
  assert.match(datamap, /const showImagery = !!enabled\.imagery && \(mapPreset === "natural" \|\| mapPreset === "terrain" \|\| mapPreset === "daily"\);/);
});
